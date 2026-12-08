"""Local, cooperative process ownership for a practice-room data directory.

All users of a data directory must acquire this lock before opening its data.
The directory and lock file must not be renamed, unlinked, or replaced while
in use. Network filesystems and hostile directory writers are not supported.
This module deliberately does not create or recover private identities.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import stat
import weakref


_owners = weakref.WeakSet()


def _close_in_forked_child() -> None:
    # A fork shares flock's open file description. Do not let the child keep
    # its parent's ownership alive after the parent exits.
    for owner in list(_owners):
        owner.close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_in_forked_child)


class OwnerBusyError(RuntimeError):
    """Another process or owner instance holds the directory lock."""


def _check_lock_file(fd: int, path: Path) -> None:
    opened = os.fstat(fd)
    entry = path.lstat()
    if (not stat.S_ISREG(opened.st_mode) or not stat.S_ISREG(entry.st_mode)
            or opened.st_nlink != 1 or entry.st_nlink != 1
            or not os.path.samestat(opened, entry)):
        raise RuntimeError("unsafe owner lock file")


class RoomOwner:
    """Nonblocking OS lock; close it only after all access to the room stops."""

    def __init__(self, directory: os.PathLike[str] | str):
        self.directory = Path(directory).resolve(strict=True)
        if not self.directory.is_dir():
            raise NotADirectoryError(self.directory)
        self._fd = None

    def acquire(self) -> RoomOwner:
        if self._fd is not None:
            raise RuntimeError("owner already acquired")
        path = self.directory / ".practice-room-owner.lock"
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
        try:
            os.set_inheritable(fd, False)
            _check_lock_file(fd, path)
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                elif os.name == "posix":
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    raise NotImplementedError("unsupported operating system")
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise OwnerBusyError("room already owned") from None
                raise
            # Recheck identity and link count after acquiring the OS lock.
            _check_lock_file(fd, path)
            self._fd = fd
            _owners.add(self)
            return self
        except BaseException:
            os.close(fd)
            raise

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            _owners.discard(self)
            os.close(fd)

    def __enter__(self) -> RoomOwner:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.close()
