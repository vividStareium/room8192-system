"""Local card-profile preferences and trusted features for the expanded joint pool."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from practice_room.application.ownership import OwnerBusyError, RoomOwner
from practice_room.content.user_island import user_deck_pool, user_island_content

from . import jc_deck_policy as deck_policy
from .jc_joint_actions import ACTOR, LOCKED_CARD


DEFAULT_DISABLED = frozenset({
    ('kitasan-black-passion', 50), ('tosen-jordan-in-my-way', 50),
    ('narita-brian-arrow', 50), ('sirius-symboli-first-star', 45),
    ('fine-motion-gratitude', 50),
})
PREFERENCES_FILE = 'jc-expanded-pool-v1.json'
_LOCK = RLock()


class PoolConflict(ValueError):
    """The pool changed since the browser last read its revision."""


def default_preferences_dir():
    local = os.environ.get('LOCALAPPDATA')
    return (Path(local) if local else Path.home() / '.config') / 'chrono-genesis-island-preferences'


def profile_key(card_id, level):
    return f'{card_id}@{level}'


@lru_cache(maxsize=1)
def _catalog():
    public = user_deck_pool(expanded=True)
    return public, {(row['card_id'], level): row for row in public['cards'] for level in row['levels']}


@dataclass(frozen=True)
class PoolSnapshot:
    revision: int
    settings: dict

    def active(self):
        return frozenset(pair for pair, (enabled, archived) in self.settings.items() if enabled and not archived)

    def public(self):
        catalog, profiles = _catalog()
        rows = [dict(card, level=level, enabled=self.settings[card_id, level][0],
                     archived=self.settings[card_id, level][1], locked=(card_id, level) == LOCKED_CARD,
                     eligible=card['character_id'] != ACTOR)
                for (card_id, level), card in profiles.items()]
        return dict(pool_revision=self.revision, cards=catalog['cards'], default_deck=catalog['default_deck'],
                    profiles=rows)


class PoolPreferences:
    """Serialize writes and publish a complete JSON file with a same-directory replacement."""
    lock = _LOCK

    def __init__(self, directory=None):
        self.path = (default_preferences_dir() if directory is None else Path(directory)) / PREFERENCES_FILE

    def read(self):
        with self.lock:
            defaults = {pair: (pair not in DEFAULT_DISABLED, False) for pair in _catalog()[1]}
            try:
                with self.path.open('rb') as stream:
                    raw = stream.read(16385)
            except FileNotFoundError:
                return PoolSnapshot(0, defaults)
            try:
                if len(raw) > 16384:
                    raise ValueError('preferences too large')
                data = json.loads(raw)
                if (type(data) is not dict or set(data) != {'revision', 'profiles'}
                        or type(data['revision']) is not int or data['revision'] < 1
                        or type(data['profiles']) is not dict):
                    raise ValueError('invalid preferences')
                for pair in defaults:
                    key = profile_key(*pair)
                    if key in data['profiles']:
                        flags = data['profiles'][key]
                        if type(flags) is not list or len(flags) != 2 or any(type(flag) is not bool for flag in flags):
                            raise ValueError('invalid profile flags')
                        defaults[pair] = tuple(flags)
                if defaults.get(LOCKED_CARD) != (True, False):
                    raise ValueError('locked card changed')
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise ValueError('本机卡池偏好格式无效，请核对设置文件。') from exc
            return PoolSnapshot(data['revision'], defaults)

    def change(self, *, revision, card_id, level, action):
        if (type(revision) is not int or revision < 0 or type(card_id) is not str or type(level) is not int
                or type(action) is not str or action not in ('enable', 'disable', 'archive', 'restore')):
            raise ValueError('卡池设置操作无效。')
        pair = card_id, level
        with self.lock:
            current = self.read()
            if current.revision != revision:
                raise PoolConflict('卡池设置已更新，请刷新后重试。')
            if pair not in current.settings:
                raise ValueError('卡号或等级未登记。')
            if pair == LOCKED_CARD:
                raise ValueError('塔可拜茵 Lv50 是联合模式的锁定卡档。')
            enabled, archived = current.settings[pair]
            if archived and action in ('enable', 'disable'):
                raise ValueError('请先取回已归档的卡档。')
            if action in ('enable', 'disable'):
                next_flags = action == 'enable', archived
            else:
                next_flags = enabled, action == 'archive'
            if next_flags == (enabled, archived):
                return current
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with RoomOwner(self.path.parent):
                    current = self.read()
                    if current.revision != revision:
                        raise PoolConflict('卡池设置已更新，请刷新后重试。')
                    settings = {**current.settings, pair: next_flags}
                    updated = PoolSnapshot(revision + 1, settings)
                    payload = dict(revision=updated.revision,
                                   profiles={profile_key(*key): flags for key, flags in settings.items()})
                    self._write(payload)
                    return updated
            except OwnerBusyError as exc:
                raise PoolConflict('另一练习房正在保存卡池设置，请刷新后重试。') from exc

    def _write(self, data):
        pending = None
        try:
            with NamedTemporaryFile(dir=self.path.parent, prefix='.jc-pool-', delete=False) as stream:
                pending = Path(stream.name)
                stream.write((json.dumps(data, ensure_ascii=True, sort_keys=True) + '\n').encode('utf-8'))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, self.path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _feature_pool():
    from practice_room.japan_cup.skills import _ids, _identities

    bundle = user_island_content(expanded=True)
    public, _ = _catalog()
    identities = _identities()[0]
    cards = []
    for row in public['cards']:
        card = bundle.cards[row['card_id']]
        hints = sorted({deck_policy.canonical_skill_name(bundle.skills[h]['legacy_name'])
                        for h in card['hint_skill_ids']})
        tags = [identities[ids[0]][5] or '' for hint in hints if len(ids := tuple(_ids(hint))) == 1]
        event = deck_policy._event_profile(card, bundle)
        profiles = {str(p['level']): deck_policy._profile(card, p, hints, tags, event) for p in card['profiles']}
        if set(profiles) != {str(level) for level in row['levels']}:
            raise ValueError('完整卡池的面板档案与公开等级不符。')
        cards.append(dict(row, features_by_level=profiles, hint_names=hints))
    return dict(schema=deck_policy.POOL_SCHEMA, cards=cards, default_deck=public['default_deck'])


@lru_cache(maxsize=1)
def registered_team_space():
    return deck_policy.TeamFeatures(_feature_pool())


def active_team_space(snapshot):
    pool = _feature_pool()
    active = snapshot.active()
    cards = []
    for card in pool['cards']:
        levels = [level for level in card['levels'] if (card['card_id'], level) in active]
        if levels and card['character_id'] != ACTOR:
            cards.append(dict(card, levels=levels))
    if len({card['character_id'] for card in cards}) < 6:
        raise ValueError('当前可用支援卡须覆盖至少六名不同角色，请在卡池设置启用更多卡档。')
    return deck_policy.TeamFeatures(dict(pool, cards=cards))
