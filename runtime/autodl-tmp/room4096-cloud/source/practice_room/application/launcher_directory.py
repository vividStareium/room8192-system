"""Read-only directory planning for the durable launcher.

Security design: the user supplies an existing, dedicated trusted parent.
This module never discovers LocalAppData, creates a directory, or changes an
ACL.  Creating a default parent with inherited permissions and tightening it
later would expose a window and is deliberately unsupported.  A future
default-parent implementation needs a creation-time protected Windows security
descriptor, no-follow/ancestor and fixed-volume validation, race analysis and
independent review before replacing this requirement.

The caller must pass durable_serve.verify_directory itself as ``verify`` (or
an equivalent reviewed implementation); this baseline predates durable_serve.
That verifier checks the fixed local volume, every reparse point, the protected
parent DACL and dangerous ancestor rights.  Its parent DACL requires an
inheritable current-user FullControl ACE and permits only the current SID,
SYSTEM, Administrators and OWNER RIGHTS; it also validates existing data
entries.  It does not establish a capability immune to subsequent renames or
ACL changes.  The eventual launcher/CLI must revalidate at point of use and
respect the verifier's no-hostile-concurrent-mutation assumption.

Missing data is only a proposal requiring explicit initialization.  Existing
empty or incomplete data is never classified as new or removed: the durable
bootstrap must open it normally and report corruption.  No archive, old path,
or user's APPDATA is searched.
"""
from dataclasses import dataclass
import os
from pathlib import Path


DATA_NAME = 'room'


@dataclass(frozen=True)
class DirectoryPlan:
    parent: Path
    data: Path
    requires_initialization: bool


def plan_directory(trusted_parent, *, verify):
    """Plan a direct child of an explicit parent without changing the disk.

    ``verify(data, parent, init)`` must raise on failure and return the verified
    data path.  Neither a returned plan nor ``requires_initialization`` grants
    consent to initialize.  An existing or dangling leaf is always treated as
    existing; the verifier must reject unsafe links and non-directories.
    """
    if not callable(verify):
        raise TypeError('durable directory verifier required')
    parent = Path(trusted_parent)
    if not parent.is_absolute():
        raise ValueError('an explicit absolute trusted parent is required')
    data = parent / DATA_NAME
    try:
        os.lstat(data)
    except FileNotFoundError:
        needs_init = True
    else:
        needs_init = False
    checked = verify(data, parent, needs_init)
    if Path(checked) != data:
        raise RuntimeError('verifier returned a different data directory')
    return DirectoryPlan(parent, data, needs_init)
