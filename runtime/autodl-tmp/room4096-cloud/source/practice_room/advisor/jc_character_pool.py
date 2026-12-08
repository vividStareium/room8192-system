"""Local character availability, independent of support-card preferences."""
from contextlib import contextmanager
from dataclasses import dataclass
import json

from practice_room.application.errors import TrainingBusy
from practice_room.application.ownership import OwnerBusyError, RoomOwner

from .jc_expanded_pool import PoolConflict, PoolPreferences


CHARACTER_ID = 'chrono-genesis'
# Register only implemented characters: stable ID, display name, default enabled.
CHARACTERS = ((CHARACTER_ID, '时代创世', True),)
PREFERENCES_FILE = 'jc-character-pool-v1.json'


class CharacterConflict(PoolConflict):
    """The caller's character revision is no longer current."""


@dataclass(frozen=True)
class CharacterSnapshot:
    revision: int
    settings: dict

    def public(self):
        return dict(character_revision=self.revision, characters=[
            dict(character_id=character_id, name=name, enabled=self.settings[character_id])
            for character_id, name, _ in CHARACTERS
        ])


class CharacterPreferences(PoolPreferences):
    """Reuse the pool's lock, local directory and atomic replacement writer.

    The independent filename, payload and revision never alter card settings.
    The shared reentrant lock also serializes admission and edits across the
    main/companion rooms; the existing directory owner protects process writes.
    """

    def __init__(self, directory=None):
        super().__init__(directory)
        self.path = self.path.with_name(PREFERENCES_FILE)

    def read(self):
        with self.lock:
            defaults = {character_id: enabled for character_id, _, enabled in CHARACTERS}
            try:
                with self.path.open('rb') as stream:
                    raw = stream.read(4097)
            except FileNotFoundError:
                return CharacterSnapshot(0, defaults)
            try:
                if len(raw) > 4096:
                    raise ValueError('preferences too large')
                data = json.loads(raw)
                if (type(data) is not dict or set(data) != {'revision', 'characters'}
                        or type(data['revision']) is not int or data['revision'] < 1
                        or type(data['characters']) is not dict
                        or any(character_id not in defaults or type(enabled) is not bool
                               for character_id, enabled in data['characters'].items())):
                    raise ValueError('invalid character preferences')
                defaults.update(data['characters'])
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise ValueError('本机马娘偏好格式无效，请核对设置文件。') from exc
            return CharacterSnapshot(data['revision'], defaults)

    def change(self, *, revision, character_id, enabled):
        if (type(revision) is not int or revision < 0
                or type(character_id) is not str or character_id not in {row[0] for row in CHARACTERS}
                or type(enabled) is not bool):
            raise ValueError('马娘设置操作无效。')
        with self.lock:
            current = self.read()
            if current.revision != revision:
                raise CharacterConflict('马娘设置已更新，请刷新后重试。')
            if current.settings[character_id] == enabled:
                return current
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with RoomOwner(self.path.parent):
                    current = self.read()
                    if current.revision != revision:
                        raise CharacterConflict('马娘设置已更新，请刷新后重试。')
                    updated = CharacterSnapshot(revision + 1, {**current.settings, character_id: enabled})
                    self._write(dict(revision=updated.revision, characters=updated.settings))
                    return updated
            except OwnerBusyError as exc:
                raise CharacterConflict('另一练习房正在保存设置，请刷新后重试。') from exc

    @contextmanager
    def admission(self):
        """Check only a new model selection/start, never an existing game's advice."""
        with self.lock:
            try:
                snapshot = self.read()
            except (OSError, ValueError) as exc:
                raise TrainingBusy('本机马娘设置无法核验，暂不能新开模型局。') from exc
            if not snapshot.settings[CHARACTER_ID]:
                raise TrainingBusy('时代创世已关闭，请在马娘设置中启用后重新配卡开局。')
            yield snapshot
