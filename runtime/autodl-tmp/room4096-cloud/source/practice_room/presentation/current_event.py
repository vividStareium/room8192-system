"""One detached display observation under the caller's existing state boundary.

No state, queue, journal, model or RNG is published here. Card/Tucker preview
and full heads use their existing separate contracts. Actor events require a
complete preview matched against the independent queue head.
Room uses its existing lock; single-threaded CLI reads use their current call
boundary. The observer needs no Room ID/revision; only the Room wrapper has them.
"""
from copy import deepcopy
from functools import partial
import json
from pathlib import Path

from practice_room.core.runtime import detached
from practice_room.events import legacy_dispatch
from .legacy_actor import ACTOR_OUTING_IDS, project_legacy_actor, project_legacy_actor_outing
from .legacy_events import build_display_context, project_legacy_event
from .zh_cn import ZhCnLexicon


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'practice-presentation-zh/v1'
_INVALID = (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError)


def _unknown(head, reason):
    result = project_legacy_event(head, None)
    result['details']['gap'] = reason
    return result


def _observe_actor(observed, raw, classified):
    try:
        config = observed._config()
        projection = project_legacy_actor(
            raw, classified, source_root=ROOT,
            runtime_snapshot=config.snapshot(),
            content_identity=deepcopy(observed.content_identity), observed_turn=observed.turn)
    except (*_INVALID, OSError):
        projection = dict(status='unknown', title=None, choices=[],
                          details=dict(gap='当前角色缺少独立运行时观察'))
    return dict(projection, kind='legacy_actor/v1')


def _observe_actor_outing(observed, raw, classified):
    try:
        config = observed._config()
        ordinary_post_action = (observed.turn_in_progress is True
                                and observed._last_ordinary_outing is True
                                and not (observed.camp_training or observed.ura_stage
                                         or observed.done or observed.final_shop))
        projection = project_legacy_actor_outing(
            raw, classified, source_root=ROOT, runtime_snapshot=config.snapshot(),
            content_identity=deepcopy(observed.content_identity), observed_turn=observed.turn,
            episode_behavior=config.episode_behavior, ordinary_post_action=ordinary_post_action)
    except (*_INVALID, OSError):
        projection = dict(status='unknown', title=None, choices=[],
                          details=dict(gap='当前角色外出缺少独立运行时观察'))
    return dict(projection, kind='legacy_actor_outing/v1')


def observe_current_event(game, *, include_actor_outings=False):
    """Return event/legacy_event only; caller owns the state read boundary.

    Clone, preview normalization and bound verification are the accepted query
    path, without inventing application identities. Card verifiers still run on
    a separate clone. For actor events the helper requires the observed manual
    preview to match the entire classified form before returning labels.
    """
    observed = deepcopy(game)
    result = dict(event=None, legacy_event=None)
    try:
        # Match /api/state's JSON representation without modifying either game.
        preview = deepcopy(observed)
        classified = preview._event_view()
        result['event'] = json.loads(json.dumps(classified, ensure_ascii=False, allow_nan=False))
    except _INVALID:
        result['legacy_event'] = _unknown(None, '当前事件预览无法独立核验')
        return result
    if not observed.pending_events:
        return result
    raw = observed.pending_events[0]
    if type(raw) is not dict:
        result['legacy_event'] = _unknown(None, '当前队列头形状未知')
        return result
    event_id = raw.get('random_event_id')
    if type(event_id) is int and event_id in (10, 11, 12, 13, 15, 16, 17):
        # Send the original typed preview to the guard, before JSON coercions.
        # A partial, automatic, mixed or modified preview cannot match.
        result['legacy_event'] = _observe_actor(observed, raw, classified)
        return result
    if include_actor_outings and type(event_id) is int and event_id in ACTOR_OUTING_IDS:
        result['legacy_event'] = _observe_actor_outing(observed, raw, classified)
        return result
    standard, tucker = 'legacy_card_candidate' in raw, 'legacy_tucker_candidate' in raw
    if standard == tucker:
        result['legacy_event'] = _unknown(None, '没有唯一的既有 legacy bound 验证路径')
        return result
    try:
        config = observed._config()
        active = observed._require_card_instances()
        if config is None or active is None or not active:
            result['legacy_event'] = _unknown(None, '缺少当前独立活动卡实例；不使用 fallback')
            return result
        verifier = (legacy_dispatch.verified_head if standard
                    else legacy_dispatch.verified_tucker_head)
        context = build_display_context(
            source_root=ROOT, runtime_snapshot=config.snapshot(),
            content_identity=deepcopy(observed.content_identity),
            active_instances=detached(active), verified_head=partial(verifier, observed))
        receipt = context.details
        head = receipt.get('head')
        if context.status != 'known':
            result['legacy_event'] = project_legacy_event(head, None, context=context)
            return result
        lexicon = ZhCnLexicon(json.loads((ROOT / 'practice_room/presentation/zh_cn.json').read_bytes()))
        result['legacy_event'] = project_legacy_event(head, lexicon, context=context)
    except (*_INVALID, OSError):
        result['legacy_event'] = _unknown(None, '当前 bound 显示材料无法核验；不回退或重分类')
    return result


def current_event_presentation(game, *, game_id, state_revision):
    """Caller holds Room.lock; return exactly five fields, never choose a version."""
    if (type(game_id) is not str or not game_id or type(state_revision) is not int
            or state_revision < 0):
        raise ValueError('invalid presentation observation identity')
    observation = observe_current_event(game, include_actor_outings=True)
    return dict(schema=SCHEMA, game_id=game_id, state_revision=state_revision,
                event=observation['event'], legacy_event=observation['legacy_event'])
