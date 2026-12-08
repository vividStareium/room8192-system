"""HTTP adapter and CLI for the local offline practice room."""
import sys
sys.dont_write_bytecode = True
import argparse
import copy
import errno
import hashlib
import hmac
import json
import math
import os
import re
import secrets  # Legacy access to the shared stdlib module.
import socket
import threading
from concurrent.futures import Future
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ui import render_practice_page
from practice_room.application.errors import (
    EventRequestConflict, RaceInputError, RaceResponseEncodingError,
    RequestFieldsError, TraceUnavailable, TrainingBusy,
)
from practice_room.application.manual import is_traced_action, public_action_error
from practice_room.content.user_island import DEFAULT_DECK, USER_PRESET, user_deck_pool, user_island_content
from practice_room.application.session import Room
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
from practice_room.advisor.jc_character_pool import CharacterConflict, CharacterPreferences
from practice_room.advisor.jc_ppo256_web import ROOM_ARCHITECTURE, architecture_fields, room_deck_pool

# Keep imports used by existing offline callers of the legacy module.
from engine import Practice
from practice_room.application.session import PRACTICE_JOURNAL_MAX_BYTES
from train_demo import TinyPolicy


DEFAULT_PORT = 8765
FALLBACK_PORT = 8766
_PRACTICE_ROOT = Path(__file__).resolve().parent
_ADVISOR_PATH = _PRACTICE_ROOT / 'models' / 'island-six-v1.json'
_EVENT_ADVISOR_PATH = _ADVISOR_PATH.with_name('island-six-events-v2.json')
_FACILITY_ADVISOR_PATH = _ADVISOR_PATH.with_name('island-six-facilities-v3.json')
_JC_COACH_PATH = _ADVISOR_PATH.with_name('island-six-jc-coach-v1.json')
_JC_SHOP_PATH = _ADVISOR_PATH.with_name('island-six-jc-shop-v1.json')
_SELECTOR_PATH = _ADVISOR_PATH.with_name('island-jc-deck-selector-coach-v2.json')
_JC_JOINT_PATH = _ADVISOR_PATH.with_name('island-jc-joint-v1.json')
_JC_JOINT_RELEASE_SHA256 = '9948727bd5d24c0fc535f8a264608550ef8f750d46ed61341a94106267424de2'
_JC_JOINT_LOCK = ('tucker-bryne-instinct', 50)
# Match FIT's INFERENCE_FILES without importing its training dependencies.
_SELECTOR_INFERENCE_FILES = (
    *(f'practice_room/advisor/{name}.py' for name in (
        'jc_coach_runner', 'jc_coach', 'jc_mixed_coach', 'jc_shop', 'jc_deck_policy',
        'runner', 'event_runner', 'planning_runner', 'features', 'event_features',
        'policy', 'event_policy', 'facility_planner', 'skill_budget',
    )),
    'practice_room/japan_cup/timing.py',
    'practice_room/japan_cup/skills.py',
    'practice_room/japan_cup/native/data_manifest.json',
)
_CUP_TIMING_SCHEMA = 'six-card-japan-cup-timing/v2'
_CUP_PHYSICS_PROFILE = 'tokyo-2400-senko-phase2-first-quarter/1'
_TURN_MODEL_SHA = 'a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5'
_JSON_RESPONSE_ERROR = '{"error":"响应编码失败，请查询当前状态和动作记录。"}'.encode('utf-8')

# Explicit mutations supported by the durable operation protocol.
_OPERATION_ROUTES = frozenset((
    '/api/action', '/api/race-conflict', '/api/event', '/api/resolve-event', '/api/clinic',
    '/api/friend-outing', '/api/buy-skill', '/api/finish-episode', '/api/build',
    '/api/recommend', '/api/finish-plan', '/api/auto-step', '/api/plan-submit',
    '/api/plan-cancel', '/api/race-accept', '/api/race-cancel', '/api/evolve', '/api/reset',
))
_QUERY_ROUTES = frozenset(('/api/state', '/api/trace', '/api/trace-export',
    '/api/presentation-zh',
    '/api/history-zh',
    '/api/skill-purchase-status', '/api/plan-status', '/api/race-status',
    '/api/evolution-status'))
_TRAINING_ROUTES = frozenset(('/api/train', '/api/train-resolve', '/api/training-episode'))
_OPERATION_ID = re.compile(r'[A-Za-z0-9_-]{1,200}\Z', re.ASCII)


def _room_timing_unavailable(code, reason):
    return dict(status='unavailable', error_code=code, reason=reason, score=None, samples=[])


def _room_finished_timing(game, release):
    version, descriptor, pin = release
    if version == 'legacy':
        from practice_room.japan_cup.timing import evaluate_finished
        return evaluate_finished(game)
    if version == 'invalid':
        return _room_timing_unavailable('release_config_invalid',
                                        '新版计时配置无效。请核对本机选择文件或完整环境双键，再重新启动本地练习房。')

    from practice_room.japan_cup import timing
    from practice_room.japan_cup.jc_candidate_bridge import BridgeError, PROFILE, evaluate_finished
    try:
        result = evaluate_finished(game, descriptor_path=descriptor, descriptor_sha256=pin)
    except BridgeError:
        return _room_timing_unavailable('backend_failed', '新版无用户对手计时未通过校验或未完成。')
    engine = result.get('engine') or {}
    inputs = (result.get('export') or {}).get('native_input')
    data = engine.get('data_sha256')
    hashes = (engine.get('candidate_manifest_sha256'), engine.get('native_sha256'),
              engine.get('database_sha256'), data.get('alpha_selected.json') if isinstance(data, dict) else None)
    if (result.get('status') != 'ok' or engine.get('descriptor_sha256') != pin
            or engine.get('native_profile') != PROFILE or not isinstance(data, dict)
            or engine.get('database_sha256') != data.get('master_sim.db')
            or not all(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) for value in hashes)
            or not isinstance(inputs, dict) or 'rival' in inputs
            or any(key in result for key in ('rival', 'rival_target_id', 'rival_gate_schedule',
                                             'mean_rival_raw_finish_seconds'))
            or tuple(row.get('seed') for row in result.get('samples', ())) != tuple(timing.SEEDS)
            or (result.get('preset') or {}).get('gate_schedule_sha256') != timing.GATE_SHA):
        return _room_timing_unavailable('invalid_receipt', '新版计时回执的版本、数据或固定赛况未通过核对。')
    return result


def _contains_secret(value, token):
    if not token:
        return False
    if isinstance(value, str):
        return token in value
    if isinstance(value, dict):
        return any(_contains_secret(k, token) or _contains_secret(v, token)
                   for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_secret(v, token) for v in value)
    return False


def _valid_operation_id(value):
    return type(value) is str and _OPERATION_ID.fullmatch(value) is not None


class StrictJSONError(ValueError):
    """Malformed, ambiguous or non-finite request JSON."""


def _strict_json_loads(raw):
    def pairs_to_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate key')
            result[key] = value
        return result

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('non-finite number')
        return number

    def reject_constant(value):
        raise ValueError('non-finite constant')

    try:
        return json.loads(raw, object_pairs_hook=pairs_to_object,
                          parse_float=finite_float, parse_constant=reject_constant)
    except (ValueError, UnicodeError, RecursionError, OverflowError) as exc:
        raise StrictJSONError('请求正文必须是无重复键且不含非有限数的有效 JSON。') from None


def _room_timing_binding(descriptor, pin):
    if (not isinstance(descriptor, str) or not descriptor or not Path(descriptor).is_absolute()
            or not isinstance(pin, str) or not re.fullmatch('[0-9a-fA-F]{64}', pin)):
        return 'invalid', None, None
    pin = pin.lower()
    return 'candidate:' + pin, descriptor, pin


def _room_timing_local_path(environ, workspace):
    local = environ.get('LOCALAPPDATA')
    if not local or not Path(local).is_absolute():
        return None
    key = hashlib.sha256(os.path.normcase(str(workspace.resolve())).encode('utf-8')).hexdigest()
    return Path(local) / 'chrono-genesis-island-preferences' / 'room-timing-releases' / (key + '.json')


def _room_timing_release(environ, workspace):
    descriptor = environ.get('UMA_JC_ROOM_TIMING_RELEASE_MANIFEST')
    pin = environ.get('UMA_JC_ROOM_TIMING_RELEASE_SHA256')
    if descriptor is not None or pin is not None:
        return _room_timing_binding(descriptor, pin)
    config = _room_timing_local_path(environ, workspace)
    if config is None:
        return 'legacy', None, None
    try:
        config.lstat()
    except FileNotFoundError:
        return 'legacy', None, None
    except OSError:
        return 'invalid', None, None
    try:
        for item in (config, *config.parents):
            info = item.lstat()
            if item.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                return 'invalid', None, None
        if not config.is_file():
            return 'invalid', None, None
        with config.open('rb') as stream:
            data = stream.read(8193)
        if len(data) > 8192:
            return 'invalid', None, None
        binding = _strict_json_loads(data)
    except (OSError, ValueError):
        return 'invalid', None, None
    if (type(binding) is not dict or set(binding) != {'schema', 'descriptor_path', 'descriptor_sha256'}
            or binding['schema'] != 'jc-room-timing-binding/v1'):
        return 'invalid', None, None
    return _room_timing_binding(binding['descriptor_path'], binding['descriptor_sha256'])


_CUP_ROOM_RELEASE = _room_timing_release(os.environ, _PRACTICE_ROOT)


def _trial_keeps_tucker(deck):
    return (isinstance(deck, (list, tuple)) and len(deck) == 6
            and all(isinstance(c, dict) and type(c.get('card_id')) is str
                    and type(c.get('level')) is int for c in deck)
            and len({c['card_id'] for c in deck}) == 6
            and any(c['card_id'] == 'tucker-bryne-instinct' and c['level'] == 50 for c in deck))


def _locked_trial_summary():
    from practice_room.advisor.jc_deck_trial import trial_summary
    summary = trial_summary()
    if summary.get('status') != 'ready':
        return dict(status='unavailable', reason='锁定塔可 Lv50 的配卡报告尚未就绪，可继续手动选卡。')
    decks = [summary.get(k) for k in ('deck', 'recommended_deck', 'reference_deck')]
    decks.extend(row.get('deck') for row in summary.get('top3', []))
    lock = summary.get('locked_card') or {}
    if (summary.get('schema') != 'jc-deck-pool-trial/tucker-v3' or summary.get('universe_size') != 252
            or lock.get('card_id') != 'tucker-bryne-instinct' or lock.get('level') != 50
            or not all(_trial_keeps_tucker(d) for d in decks)):
        return dict(status='unavailable', reason='报告与塔可 Lv50 锁定条件不符，无法预填。')
    return summary


def _file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _selector_inference_matches(digests):
    # Resolve only the fixed local contract. Artifact-provided paths are never opened.
    if type(digests) is not dict or digests.keys() != set(_SELECTOR_INFERENCE_FILES):
        return False
    for name in _SELECTOR_INFERENCE_FILES:
        path = _PRACTICE_ROOT / name
        if path.resolve() != path or digests[name] != _file_sha256(path):
            return False
    return True


def _select_coach_deck(body):
    if type(body) is not dict or set(body) != {'character','selected'} or body['character'] != 'chrono-genesis':
        raise ValueError('请先选择时代创世。')
    kept = body['selected']
    if type(kept) is not list or len(kept)>5 or any(type(s) is not dict or set(s)!={'card_id','level'}
            or type(s['card_id']) is not str or type(s['level']) is not int
            or s['card_id']=='tucker-bryne-instinct' for s in kept):
        raise ValueError('可额外保留最多五张不同的收录支援卡。塔可 Lv50 已锁定。')
    if _SELECTOR_PATH.resolve() != _SELECTOR_PATH or not _SELECTOR_PATH.is_file():
        raise TrainingBusy('日本杯教练配卡训练结果未装载，请核对本地 island-jc-deck-selector-coach-v2.json。')
    from practice_room.advisor.jc_deck_policy import load_selector, recommend
    try:
        model = load_selector(_SELECTOR_PATH)
        training = model['training']
        if (training['policy'] != 'deployed_japan_cup_coach'
                or training['coach_sha256'] != _file_sha256(_JC_COACH_PATH)
                or training['shop_sha256'] != _file_sha256(_JC_SHOP_PATH)
                or not _selector_inference_matches(training['inference_sha256'])):
            raise ValueError('selector and deployed coach provenance differ')
        digest = model['_file_sha256']
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise TrainingBusy('配卡训练结果未通过教练、购物权重及推理源码校验。') from exc
    result=recommend(None,model,locked=[dict(card_id='tucker-bryne-instinct',level=50)],
                     selected=kept,character=body['character'])
    deck=result['deck']
    if result.get('status')!='ready' or result.get('model_sha256')!=digest or not _trial_keeps_tucker(deck):
        raise ValueError('选卡模型回执版本或塔可锁卡条件不符。')
    ordered=[dict(card_id=c['card_id'],level=c['level']) for c in deck]
    identity=hashlib.sha256(json.dumps(ordered,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if result.get('deck_identity_sha256')!=identity or any(s not in ordered for s in kept):
        raise ValueError('模型返回的六槽与保留条件不符。')
    result.pop('evaluation_policy', None)
    return dict(result, character='chrono-genesis', selected=kept, deck=ordered,
                policy=training['policy'], training_policy=training['policy'],
                coach_sha256=training['coach_sha256'], shop_sha256=training['shop_sha256'])


def _joint_team_space(snapshot=None):
    if snapshot is not None:
        from practice_room.advisor.jc_expanded_pool import active_team_space

        return active_team_space(snapshot)
    from practice_room.advisor.jc_deck_policy import TeamFeatures

    pool = user_deck_pool()
    if len(pool['cards']) != 11 or any(len(card['levels']) != 1 for card in pool['cards']):
        raise ValueError('联合模型第一阶段只使用现有十一张单等级支援卡。')
    return TeamFeatures(pool)


def _load_joint_bundle():
    try:
        from practice_room.advisor import jc_joint_actions, jc_joint_model

        if _JC_JOINT_PATH.resolve() != _JC_JOINT_PATH:
            raise ValueError('unexpected weight location')
        digest = _file_sha256(_JC_JOINT_PATH)
        if digest != _JC_JOINT_RELEASE_SHA256:
            raise TrainingBusy('日本杯联合权重 SHA-256 与正式发布不一致。')
        model = jc_joint_model.load_model(_JC_JOINT_PATH, expected_dimensions=jc_joint_actions.FEATURE_DIMS)
        if model.prior_weight != 0:
            raise ValueError('exploration prior must be disabled during inference')
        if _file_sha256(_JC_JOINT_PATH) != digest:
            raise ValueError('weights changed during load')
    except FileNotFoundError as exc:
        raise TrainingBusy('缺少日本杯联合权重 island-jc-joint-v1.json。') from exc
    except ImportError as exc:
        raise TrainingBusy('日本杯联合推理组件尚未安装。') from exc
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise TrainingBusy('日本杯联合权重未通过加载校验。') from exc
    return dict(model=model, model_sha256=digest)


def _rank_joint(bundle, kind, options):
    from practice_room.advisor.jc_joint_model import score_options

    scores = score_options(bundle['model'], kind, options)
    if len(scores) != len(options) or any(not math.isfinite(s) for s in scores):
        raise ValueError('联合模型评分与当前候选不一致。')
    return sorted(zip(options, scores, strict=True), key=lambda row: (-row[1], str(row[0]['id'])))


def _check_pool_revision(provided, current):
    if type(provided) is not int or provided < 0:
        raise ValueError('请使用当前卡池版本生成联合配卡。')
    if provided != current:
        raise TrainingBusy('卡池设置已变化，请关闭选卡窗口后重新配卡。')


def _joint_deck(body, bundle, snapshot=None, *, session=None):
    from practice_room.advisor.jc_joint_actions import ACTOR, card_options, final_slots

    if type(body) is not dict or set(body) != {'character', 'selected'} or body['character'] != 'chrono-genesis':
        raise ValueError('联合配卡仅支持时代创世。')
    kept = body['selected']
    if type(kept) is not list or len(kept) > 5 or any(
            type(row) is not dict or set(row) != {'card_id', 'level'}
            or type(row['card_id']) is not str or type(row['level']) is not int for row in kept):
        raise ValueError('可额外保留最多五张收录支援卡，请核对卡号和等级。')
    space = _joint_team_space(snapshot)
    chosen = [_JC_JOINT_LOCK, *((row['card_id'], row['level']) for row in kept)]
    if any(pair not in space.cards for pair in chosen):
        raise ValueError('额外保留卡须为当前已启用、未归档且可用于时代创世的卡档。')
    owners = {space.cards[pair][0] for pair in chosen}
    if ACTOR in owners or len(owners) != len(chosen):
        raise ValueError('塔可 Lv50 已锁定，额外保留卡须为不同角色且等级已收录。')
    if bundle.get('policy') == 'ppo256':
        from practice_room.advisor.jc_ppo256_web import deck_proposal
        result = deck_proposal(body, bundle, space, snapshot, session=session)
        if result.get('architecture') == ROOM_ARCHITECTURE:
            result['deck_pool'] = room_deck_pool(space, user_deck_pool(expanded=snapshot is not None),
                                                snapshot.revision if snapshot is not None else None)
        return result
    steps = []
    while len(chosen) < 6:
        options = card_options(space, chosen)
        legal = [pair for pair in space.legal(chosen) if space.cards[pair][0] != ACTOR]
        if len(options) != len(legal) or {row['choice'] for row in options} != set(legal):
            raise ValueError('联合配卡候选与当前卡池不一致。')
        ranked = _rank_joint(bundle, 'deck', options)
        candidates = [dict(card_id=option['choice'][0], level=option['choice'][1], score=score)
                      for option, score in ranked]
        pair = ranked[0][0]['choice']
        chosen.append(pair)
        steps.append(dict(selected=dict(card_id=pair[0], level=pair[1]), candidates=candidates))
    deck = [dict(card_id=cid, level=level) for cid, level in final_slots(chosen)]
    identity = hashlib.sha256(json.dumps(deck, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    result = dict(status='ready', mode='joint', character=body['character'], selected=kept, deck=deck, steps=steps,
                  deck_identity_sha256=identity, model_sha256=bundle['model_sha256'])
    if snapshot is not None:
        result['pool_revision'] = snapshot.revision
    return result


class UserIslandRoom(Room):
    """Manual-only memory room. Its token, journal and browser origin are separate."""
    manual_preset = USER_PRESET

    _REQUEST_FIELDS = {**Room._REQUEST_FIELDS, '/api/reset': Room._REQUEST_FIELDS['/api/reset'] |
                       {'deck', 'expected_game_id', 'expected_state_revision', 'coach_setup', 'joint_setup'}}

    def __init__(self, *, episode_behavior=CURRENT_EPISODE_BEHAVIOR, deck=None, coach_setup=None, joint_setup=None,
                 pool_preferences=None, ppo_registry=None, character_preferences=None):
        from practice_room.advisor.jc_ppo256_web import Registry
        self._ppo_registry = ppo_registry if ppo_registry is not None else Registry()
        if coach_setup is not None and joint_setup is not None:
            raise ValueError('开局只能选择一种配卡模式。')
        self._jc_setup = None
        self._joint_bundle = None
        self._pool_preferences = pool_preferences
        self._character_preferences = (character_preferences if character_preferences is not None else
                                       CharacterPreferences(pool_preferences.path.parent if pool_preferences else None))
        model_setup = coach_setup is not None or joint_setup is not None
        with self._character_preferences.admission() if model_setup else nullcontext():
            pairs = self._verify_coach_setup(deck, episode_behavior, coach_setup) if coach_setup is not None else None
            with pool_preferences.lock if pool_preferences is not None and joint_setup is not None else nullcontext():
                joint = self._verify_joint_setup(deck, episode_behavior, joint_setup) if joint_setup is not None else None
                content = user_island_content(deck) if deck is not None else None
                super().__init__(episode_behavior=episode_behavior, content=content)
        if pairs is not None:
            self._jc_setup = self.game_id, pairs
        if joint is not None:
            self._joint_bundle = dict(joint, game=self.game_id)
        self._advisor_model = None
        self._advisor_game_id = None
        self._event_model = None
        self._event_load_note = ''
        self._facility_model = None
        self._facility_note = ''
        self._skill_budget_read = None
        self._japan_cup_read = None
        self._jc_bundle = None
        self._jc_reads = {}
        self._pool_read = None

    def dispatch(self, route, body):
        # Only PPO's sampled turn button supplies a version on these legacy
        # routes. Compare and commit under the same room lock, including retries.
        if (route in ('/api/action', '/api/friend-outing') and type(body) is dict
                and ('expected_game_id' in body or 'expected_state_revision' in body)):
            with self.lock:
                if not self._joint_bundle or self._joint_bundle.get('policy') != 'ppo256':
                    return super().dispatch(route, body)
                if (self._joint_bundle['game'] != self.game_id
                        or body.get('expected_game_id') != self.game_id
                        or type(body.get('expected_state_revision')) is not int
                        or body['expected_state_revision'] != self.state_revision):
                    raise TrainingBusy('PPO 采样动作所属的局面已变化，请重新读取。')
                action = {k: v for k, v in body.items() if k not in ('expected_game_id', 'expected_state_revision')}
                return super().dispatch(route, action)
        return super().dispatch(route, body)

    def _advisor_matches(self, deck):
        return (self._episode_behavior == CURRENT_EPISODE_BEHAVIOR
                and sorted((c['card_id'], c['level']) for c in deck) == sorted(DEFAULT_DECK))

    def manual_deck_pool(self):
        with self.lock:
            pool = user_deck_pool()
            catalog = {row['card_id']: row for row in pool['cards']}
            current = self.game._config().values['card_instances']
            missing = [(r['card_id'], r['level']) for r in current
                       if r['level'] not in catalog.get(r['card_id'], {}).get('levels', ())]
            if missing:
                expanded = {row['card_id']: row for row in user_deck_pool(expanded=True)['cards']}
                for card_id, level in missing:
                    if card_id in catalog:
                        catalog[card_id] = dict(catalog[card_id], levels=[*catalog[card_id]['levels'], level])
                    else:
                        catalog[card_id] = dict(expanded[card_id], levels=[level])
                pool['cards'] = list(catalog.values())
            return dict(pool, active_game=self.game_version())

    @staticmethod
    def _verify_coach_setup(deck, episode_behavior, selected):
        if episode_behavior != CURRENT_EPISODE_BEHAVIOR or not _trial_keeps_tucker(deck):
            raise ValueError('智能配卡开局需要当前规则的合法六卡及塔可 Lv50。')
        proposal = _select_coach_deck(dict(character='chrono-genesis', selected=selected))
        if deck != proposal['deck']:
            raise TrainingBusy('当前选卡模型的六槽与确认内容不一致，请重新生成。')
        return proposal['coach_sha256'], proposal['shop_sha256']

    def _verify_joint_setup(self, deck, episode_behavior, setup):
        if episode_behavior != CURRENT_EPISODE_BEHAVIOR or not _trial_keeps_tucker(deck):
            raise ValueError('联合配卡开局需要当前规则的合法六卡及塔可 Lv50。')
        required = {'selected', 'model_sha256'}
        ppo = type(setup) is dict and setup.get('policy') == 'ppo256'
        if ppo:
            required.add('policy')
        if self._pool_preferences is not None:
            required.add('pool_revision')
        if (type(setup) is not dict or set(setup) != required
                or type(setup['model_sha256']) is not str or not re.fullmatch('[0-9a-f]{64}', setup['model_sha256'])):
            raise ValueError('联合配卡开局参数无效。')
        snapshot = None
        if self._pool_preferences is not None:
            snapshot = self._pool_preferences.read()
            _check_pool_revision(setup['pool_revision'], snapshot.revision)
        bundle = self._ppo_registry.get(setup['model_sha256']) if ppo else _load_joint_bundle()
        if bundle['model_sha256'] != setup['model_sha256']:
            raise TrainingBusy('联合权重已变化，请重新生成六槽。')
        session = None
        if ppo:
            session = self.game_version() if hasattr(self, 'game_id') else self._ppo_registry.opening_session
        proposal = _joint_deck(dict(character='chrono-genesis', selected=setup['selected']), bundle,
                               snapshot, session=session)
        if deck != proposal['deck']:
            raise TrainingBusy('联合模型生成的六槽与确认内容不一致，请重新生成。')
        if snapshot is not None:
            _check_pool_revision(snapshot.revision, self._pool_preferences.read().revision)
        return dict(bundle, expanded=snapshot is not None)

    @staticmethod
    def _jc_pool_eligible(game):
        try:
            from practice_room.advisor.jc_coach_runner import require_pool_coach
            require_pool_coach(game)
        except (ImportError, ValueError):
            # TimingError (including wrong_domain) derives from ValueError.
            return False
        return True

    def _reset_locked(self, body):
        model_setup = 'joint_setup' in body or 'coach_setup' in body
        with self._character_preferences.admission() if model_setup else nullcontext():
            if 'joint_setup' in body and self._pool_preferences is not None:
                with self._pool_preferences.lock:
                    return self._reset_deck_locked(body)
            return self._reset_deck_locked(body)

    def _reset_deck_locked(self, body):
        pairs = None
        joint = None
        if 'joint_setup' in body:
            if set(body) - {'joint_setup', 'deck', 'expected_game_id', 'expected_state_revision', 'preset_id', 'seed'}:
                raise ValueError('联合开局使用当前默认练习规则，不能组合其他设置。')
            joint = self._verify_joint_setup(body.get('deck'), self._episode_behavior, body['joint_setup'])
            body = {k: v for k, v in body.items() if k != 'joint_setup'}
        if 'coach_setup' in body:
            pairs = self._verify_coach_setup(body.get('deck'), self._episode_behavior, body['coach_setup'])
            body = {k: v for k, v in body.items() if k != 'coach_setup'}
        response = super()._reset_locked(body)
        self._jc_setup = (self.game_id, pairs) if pairs is not None else None
        self._joint_bundle = dict(joint, game=self.game_id) if joint is not None else None
        self._jc_bundle = None
        self._jc_reads.clear()
        self._add_jc_state(response, response['jc_coach_eligible'])
        return response

    def _jc_mode(self, eligible):
        if self._joint_bundle is not None and self._joint_bundle['game'] == self.game_id:
            return 'joint'
        if self._jc_setup is not None and self._jc_setup[0] == self.game_id:
            return 'auto'
        return 'manual' if eligible else None

    def _add_jc_state(self, state, eligible):
        state['jc_coach_mode'] = self._jc_mode(eligible)
        state.pop('jc_model_sha256', None)
        state.pop('jc_policy', None)
        state.pop('jc_architecture', None)
        state.pop('jc_room_action_schema', None)
        if state['jc_coach_mode'] == 'joint':
            state['jc_model_sha256'] = self._joint_bundle['model_sha256']
            if self._joint_bundle.get('policy') == 'ppo256':
                state['jc_policy'] = 'ppo256'
                state.update({'jc_' + key: value for key, value in architecture_fields(self._joint_bundle).items()})

    def _state_locked(self, report, game=None):
        state = super()._state_locked(report, game)
        deck = state['configuration']['selected']['deck']
        state['six_card_advisor'] = self._advisor_matches(deck)
        state['pool_user_room'] = self._episode_behavior == CURRENT_EPISODE_BEHAVIOR
        state['japan_cup_timing_version'] = _CUP_ROOM_RELEASE[0]
        state['tucker_trial_room'] = state['pool_user_room'] and _trial_keeps_tucker(deck)
        current = self.game if game is None else game
        eligible = self._jc_pool_eligible(current)
        state['jc_coach_eligible'] = eligible
        self._add_jc_state(state, eligible)
        if (state['six_card_advisor'] or eligible) and state['game']['event']:
            state['advisor_event_key'] = self._event_key(state['game']['event'])
        return state

    @staticmethod
    def _event_key(event):
        raw = json.dumps(event, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(raw.encode('ascii')).hexdigest()

    def _load_advisors(self):
        self._advisor_model = self._event_model = self._advisor_game_id = None
        self._facility_model = None
        self._facility_note = ''
        self._event_load_note = ''
        try:
            from practice_room.advisor.policy import load_model, LIMIT_BYTES
            if _ADVISOR_PATH.resolve() != _ADVISOR_PATH or _ADVISOR_PATH.stat().st_size > LIMIT_BYTES:
                raise ValueError('unexpected turn weights')
            with _ADVISOR_PATH.open('rb') as source:
                if hashlib.sha256(source.read(LIMIT_BYTES + 1)).hexdigest() != _TURN_MODEL_SHA:
                    raise ValueError('unexpected V1 checksum')
            self._advisor_model = load_model(_ADVISOR_PATH)
            with _ADVISOR_PATH.open('rb') as source:
                if hashlib.sha256(source.read(LIMIT_BYTES + 1)).hexdigest() != _TURN_MODEL_SHA:
                    raise ValueError('V1 changed during load')
        except FileNotFoundError:
            raise TrainingBusy('未找到 V1 回合权重 island-six-v1.json。事件模型也需要此版本。') from None
        except (ImportError, OSError, ValueError, TypeError, KeyError, OverflowError):
            raise TrainingBusy('V1 回合权重未通过版本或完整性校验，无法加载配套事件模型。') from None
        self._advisor_game_id = self.game_id
        try:
            if _EVENT_ADVISOR_PATH.resolve() != _EVENT_ADVISOR_PATH:
                raise ValueError('unexpected event file location')
            if not _EVENT_ADVISOR_PATH.is_file():
                raise FileNotFoundError
            from practice_room.advisor.event_policy import load_event_model
            self._event_model = load_event_model(_EVENT_ADVISOR_PATH)
        except FileNotFoundError:
            self._event_load_note = '未找到事件权重 island-six-events-v2.json。V1 回合建议可用。'
        except (ImportError, OSError, ValueError, TypeError, KeyError, OverflowError):
            self._event_load_note = 'V2 事件模型未通过加载校验，请核对版本与文件。V1 回合建议可用。'
        try:
            if _FACILITY_ADVISOR_PATH.resolve() != _FACILITY_ADVISOR_PATH:
                raise ValueError('unexpected facility file location')
            if not _FACILITY_ADVISOR_PATH.is_file():
                raise FileNotFoundError
            from practice_room.advisor.facility_planner import load_facility_model
            self._facility_model = load_facility_model(_FACILITY_ADVISOR_PATH)
        except FileNotFoundError:
            self._facility_note = ('未找到建设模型所需的配套权重或输入资料。' if _FACILITY_ADVISOR_PATH.is_file()
                                   else '未找到 V3 建设权重 island-six-facilities-v3.json。')
        except (ImportError, OSError, ValueError, TypeError, KeyError, OverflowError):
            self._facility_note = 'V3 建设模型未通过版本或文件校验。'

    def _advisor_status(self):
        current = self._advisor_game_id == self.game_id
        return dict(loaded=current and self._advisor_model is not None,
                    event_loaded=current and self._event_model is not None,
                    event_note=self._event_load_note if current else '',
                    facility_loaded=current and self._facility_model is not None,
                    facility_note=self._facility_note if current else '')

    @staticmethod
    def _event_options(candidate, visible, *, quote_ratings):
        from practice_room.advisor.event_features import _describe, encode_event
        if not quote_ratings:
            # Keep normal shop prices and projected hint levels. A PPO display
            # has no rating estimate, just like its neural event features.
            candidate = copy.copy(candidate)
            candidate._skill_plan_increment = lambda name: dict(value=None, status='unquoted')
        observation = encode_event(candidate)
        actions = {a['id']: a for a in observation['actions']}
        choices = visible['choices']
        if (list(actions) != list(range(len(choices))) or len(actions) != len(observation['actions'])
                or any(type(i) is not int or a['label'] != choices[i]['label'] for i, a in actions.items())):
            raise ValueError('事件模型的选项与当前事件不一致。')
        options = []
        state = observation['state']
        for i, action in actions.items():
            effects = [branch['effect'] for branch in action['branches']]
            context = []
            if any(e['hp'] or e['max_hp'] for e in effects):
                context.append(f"当前体力 {state['hp']}/{state['max_hp']}")
            for k, name in enumerate(('速度', '持久力', '力量', '意志力', '智力')):
                if any(e['stats'][k] for e in effects):
                    context.append(f"{name} {state['stats'][k]}/{state['caps'][k]}")
            risks = list(action['risks'])
            for hint in (hint for effect in effects for hint in effect['hints']):
                if hint['price_status'] != 'known' or (quote_ratings and hint['score_increment'] is None):
                    problem = '价格或评分资料不全' if quote_ratings else '价格资料不全'
                    risks.append(f"{hint['name']}的{problem}")
            common = action.get('common_effect')
            options.append(dict(id=i, label=action['label'], summary=action['summary'],
                                common_summary=_describe(common) if common is not None else '',
                                complete=action['effect_known'] and not risks, risks=list(dict.fromkeys(risks)),
                                selectable=action['selectable'], context=context,
                                alternatives=len(effects) > 1,
                                reference_only=any(b['reference_only'] for b in action['branches'])))
        return observation, options

    def _event_ranking(self, body, *, candidate=None, coach_rank=None):
        candidate = copy.deepcopy(self.game) if candidate is None else candidate
        visible = candidate._event_view()
        if not visible or self._event_key(visible) != body['event_key']:
            raise TrainingBusy('当前事件已变化，请查看新事件。')
        if coach_rank is None and self._event_model is None:
            raise TrainingBusy(self._event_load_note or '请先加载事件模型。')
        from practice_room.advisor.event_policy import rank_event
        observation, options = self._event_options(candidate, visible, quote_ratings=True)
        legal = [row['id'] for row in options if row['selectable']]
        ranked = []
        if len(legal) > 1:
            ranked = coach_rank(candidate) if coach_rank is not None else rank_event(self._event_model, observation)
        if len(legal) < 2:
            return dict(**body, options=options, ranking=[])
        if (len(ranked) != len(legal) or {r['id'] for r in ranked} != set(legal)
                or any(not math.isfinite(r['score']) for r in ranked)):
            raise ValueError('事件模型的排序与当前选项不一致。')
        return dict(**body, options=options, ranking=[dict(id=r['id'], score=r['score']) for r in ranked])

    def _check_advisor_snapshot(self, body):
        if (body['game_id'], body['state_revision']) != (self.game_id, self.state_revision):
            raise TrainingBusy('当前局或回合已变化，请刷新后重新查看。')
        config = self.game._config()
        if (config.identity['preset_id'] != USER_PRESET
                or not self._advisor_matches(config.values['card_instances'])):
            raise TrainingBusy('此模型仅适用于指定等级的六卡用户房。')

    def _check_pool_snapshot(self, body):
        if (body['game_id'], body['state_revision']) != (self.game_id, self.state_revision):
            raise TrainingBusy('练习局已变化，请重新查看。')
        from practice_room.japan_cup.timing import require_timing_domain
        require_timing_domain(self.game)

    def pool_advice(self, body):
        if (type(body) is not dict or set(body) != {'game_id','state_revision','draft'}
                or type(body['game_id']) is not str or type(body['state_revision']) is not int):
            raise ValueError('卡池养法需要当前局面和草稿。')
        with self.lock:
            self._check_pool_snapshot(body)
            if not _trial_keeps_tucker(self.game.card_instances):
                raise TrainingBusy('配卡试验养法要求塔可 Lv50。手动练习和合法成品计时可继续使用。')
            key = json.dumps(body, sort_keys=True)
            game = None
            if self._pool_read is not None and self._pool_read[0] == key:
                future = self._pool_read[1]
            else:
                game = copy.deepcopy(self.game)
                future = Future()
                self._pool_read = key, future
        if game is not None:
            try:
                from practice_room.advisor.jc_deck_trial import pool_advice
                from practice_room.advisor.runner import optional_race
                if game.planning:
                    self._replay_coach_draft(game, body['draft'])
                elif body['draft'] != []:
                    raise ValueError('当前阶段不接受建设草稿。')
                advice = dict(pool_advice(game))
                if advice.get('kind')=='facility':
                    prefix = len(game.plan)
                    game.recommend()
                    advice['steps'] = game.plan[prefix:]
                elif advice.get('kind')=='event':
                    advice['label'] = game._event_view()['choices'][advice['choice']]['label']
                elif advice.get('kind')=='turn' and advice['choice']==7 and (race:=optional_race(game)):
                    advice['race_id'] = race.race_id
                future.set_result(advice)
            except Exception as exc:
                future.set_exception(exc)
                with self.lock:
                    if self._pool_read == (key, future):
                        self._pool_read = None
        advice = future.result()
        with self.lock:
            self._check_pool_snapshot(body)
        return dict(**body, advice=copy.deepcopy(advice))

    def _budget_advice(self, body):
        # Coalesce reads across tabs. Only the owner computes; waiters never hold the room lock.
        version = (body['game_id'], body['state_revision'])
        with self.lock:
            self._check_advisor_snapshot(body)
            candidate = None
            if self._skill_budget_read is not None and self._skill_budget_read[0] == version:
                future = self._skill_budget_read[1]
            else:
                candidate = copy.deepcopy(self.game)
                future = Future()
                self._skill_budget_read = (version, future)
        if candidate is not None:
            try:
                from practice_room.advisor.skill_budget import skill_advice
                future.set_result(skill_advice(candidate))
            except Exception as exc:
                future.set_exception(exc)
                with self.lock:
                    if self._skill_budget_read == (version, future):
                        self._skill_budget_read = None
        result = future.result()
        with self.lock:
            self._check_advisor_snapshot(body)
        return dict(**body, advice=copy.deepcopy(result))

    def _facility_advice(self, body):
        with self.lock:
            self._check_advisor_snapshot(body)
            model = self._facility_model
            if self._advisor_game_id != self.game_id or model is None:
                raise TrainingBusy(self._facility_note or '请先加载 V3 建设模型。')
            candidate = copy.deepcopy(self.game)
        draft = body['draft']
        if (type(draft) is not list or len(draft) > 6 or any(
                type(c) is not dict or set(c) != {'type', 'branch'}
                or type(c['type']) is not int or not 0 <= c['type'] <= 5
                or type(c['branch']) is not bool for c in draft)):
            raise ValueError('建设草稿格式无效。')
        from practice_room.advisor.facility_planner import facility_advice
        for c in draft:
            candidate.choose_facility(c['type'], c['branch'])
        result = facility_advice(candidate, model)
        with self.lock:
            self._check_advisor_snapshot(body)
            if self._facility_model is not model:
                raise TrainingBusy('建设模型已重新加载，请重新查看。')
        return dict(**body, advice=result)

    def japan_cup_finish(self, body):
        fields = {'game_id', 'state_revision'}
        if (type(body) is not dict or set(body) not in (fields, fields | {'retry_after'})
                or type(body['game_id']) is not str or type(body['state_revision']) is not int):
            raise ValueError('请提供当前练习局及状态版本。')
        retry = body.get('retry_after')
        if 'retry_after' in body and (type(retry) is not int or retry < 1):
            raise ValueError('重试标识无效。')
        retryable = {'timing_not_installed','backend_missing','data_missing','data_mismatch',
                     'backend_io_error','backend_changed','backend_timeout','backend_failed','timing_error',
                     'skill_catalog_timeout','invalid_receipt'}
        release = _CUP_ROOM_RELEASE
        version = (body['game_id'], body['state_revision'], _CUP_TIMING_SCHEMA, _CUP_PHYSICS_PROFILE, release[0])
        with self.lock:
            self._check_pool_snapshot(body)
            if not self.game.done or self.game.final_shop:
                raise TrainingBusy('请先确认终局购买并结束练习。')
            candidate = None
            current = self._japan_cup_read
            attempt, future = (current[1:] if current and current[0] == version else (0, None))
            explicit_retry = (future is not None and retry == attempt and future.done()
                              and future.result().get('status') == 'unavailable'
                              and future.result().get('error_code') in retryable)
            if future is None or explicit_retry:
                candidate = copy.deepcopy(self.game)
                attempt += 1
                future = Future()
                self._japan_cup_read = (version, attempt, future)
        if candidate is not None:
            try:
                result = _room_finished_timing(candidate, release)
                if result.get('status') == 'ok' and (
                        result.get('schema') != _CUP_TIMING_SCHEMA or result.get('objective') != '-mean_raw_seconds'
                        or result.get('engine',{}).get('physics_profile') != _CUP_PHYSICS_PROFILE
                        or len(result.get('samples', ())) != 36 or type(result.get('mean_raw_seconds')) not in (int,float)
                        or not math.isfinite(result['mean_raw_seconds']) or result['mean_raw_seconds'] <= 0
                        or result.get('score') != -result['mean_raw_seconds']):
                    result = dict(status='unavailable',error_code='invalid_receipt',
                                  reason='计时版本或时钟口径未通过核对，请检查支持季度窗的 36 场均衡闸位版本。',score=None,samples=[])
            except ImportError:
                result = dict(status='unavailable', error_code='timing_not_installed',
                              reason='本地日本杯计时组件尚未安装或无法导入。', score=None, samples=[])
            except Exception:
                result = dict(status='unavailable', error_code='timing_error',
                              reason='本地计时未能完成，无法报告本局用时。', score=None, samples=[])
            future.set_result(result)
        result = future.result()
        with self.lock:
            self._check_pool_snapshot(body)
            if release != _CUP_ROOM_RELEASE:
                raise TrainingBusy('计时版本已变化，请重新读取当前成品。')
        return dict(game_id=version[0], state_revision=version[1], attempt=attempt, timing_version=release[0],
                    can_retry=result.get('status')=='unavailable' and result.get('error_code') in retryable,
                    timing=copy.deepcopy(result))

    def advisor(self, route, body):
        keys = {'game_id', 'state_revision'}
        if route == '/api/advisor-event':
            keys.add('event_key')
        if route == '/api/advisor-facility':
            keys.add('draft')
        if (set(body) != keys or type(body['game_id']) is not str
                or type(body['state_revision']) is not int):
            raise ValueError('请使用当前练习局和状态版本查看建议。')
        if route == '/api/advisor-skills':
            return self._budget_advice(body)
        if route == '/api/advisor-facility':
            return self._facility_advice(body)
        with self.lock:
            self._check_advisor_snapshot(body)
            if route == '/api/advisor-load':
                self._load_advisors()
            if route in ('/api/advisor-load', '/api/advisor-status'):
                return dict(**body, **self._advisor_status())
            if self._advisor_model is None or self._advisor_game_id != self.game_id:
                raise TrainingBusy('请先加载六卡模型。')
            if route == '/api/advisor-event':
                return self._event_ranking(body)
            from practice_room.advisor.features import encode
            from practice_room.advisor.policy import predict
            from practice_room.advisor.runner import optional_race
            candidate = copy.deepcopy(self.game)
            observation = encode(candidate)
            members = {a['id']: a['members'] for a in observation['actions']}
            ranked = predict(self._advisor_model, observation) if members else []
            if (len(ranked) != len(members) or {r['id'] for r in ranked} != set(members)
                    or any(not math.isfinite(r['score']) for r in ranked)):
                raise ValueError('模型排序与当前可选行动不一致。')
            ranking = []
            for row in ranked:
                quantiles = row['terminal_quantiles']
                if (len(quantiles) != 5 or not all(math.isfinite(q) for q in quantiles)
                        or list(quantiles) != sorted(quantiles)):
                    raise ValueError('模型终局分位点无效。')
                ranking.append(dict(id=row['id'], score=row['score'], members=members[row['id']],
                                    terminal_range=[quantiles[0], quantiles[-1]]))
            if 7 in members and (race := optional_race(candidate)) is not None:
                next(row for row in ranking if row['id'] == 7)['race_id'] = race.race_id
            return dict(**body, ranking=ranking)

    def _check_jc_snapshot(self, body):
        if (body['game_id'], body['state_revision']) != (self.game_id, self.state_revision):
            raise TrainingBusy('当前局或回合已变化，请刷新后重新查看。')
        if not self._jc_pool_eligible(self.game):
            raise TrainingBusy('日本杯用时策略需要通过校验的当前用户房六卡及塔可 Lv50。')
        deck = self.game._config().values['card_instances']
        return self._jc_mode(False) in ('auto', 'joint') or not self._advisor_matches(deck)

    def _jc_load(self, pool):
        self._jc_bundle = None
        self._jc_reads.clear()
        paths = (_JC_COACH_PATH, _JC_SHOP_PATH)
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise TrainingBusy('日本杯用时策略缺少本地权重：' + '、'.join(missing))
        try:
            if any(p.resolve() != p for p in paths):
                raise ValueError('unexpected weight location')
            from practice_room.advisor.jc_coach import load_coach_model
            from practice_room.advisor.jc_shop import load_shop_model
            digests = tuple(map(_file_sha256, paths))
            if self._jc_mode(True) == 'auto' and digests != self._jc_setup[1]:
                raise ValueError('weights differ from the confirmed selector setup')
            coach = load_coach_model(_JC_COACH_PATH, _JC_SHOP_PATH)
            shop = load_shop_model(_JC_SHOP_PATH)
            if digests != tuple(map(_file_sha256, paths)):
                raise ValueError('weights changed during load')
        except FileNotFoundError as exc:
            name = Path(exc.filename).name if exc.filename else '参考资料'
            raise TrainingBusy('日本杯用时策略缺少配套文件：' + name) from exc
        except ImportError as exc:
            raise TrainingBusy('日本杯教练或购物推理组件未安装。') from exc
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            raise TrainingBusy('日本杯用时策略未通过配套权重或推理契约校验。') from exc
        self._jc_bundle = dict(game=self.game_id, pool=pool, coach=coach, shop=shop, digests=digests)

    def jc_coach(self, kind, body):
        fields = {'game_id', 'state_revision'}
        if kind == 'event':
            fields.add('event_key')
        if kind == 'facility':
            fields.add('draft')
        if (type(body) is not dict or set(body) != fields or type(body['game_id']) is not str
                or type(body['state_revision']) is not int):
            raise ValueError('日本杯建议需要当前局面标识。')
        with self.lock:
            pool = self._check_jc_snapshot(body)
            joint = self._jc_mode(False) == 'joint'
            if kind == 'load' and not joint:
                self._jc_load(pool)
            bundle = self._joint_bundle if joint else self._jc_bundle
            loaded = bundle is not None and bundle['game'] == self.game_id and (joint or bundle['pool'] == pool)
            response = dict(**body, goal='japan-cup-time', pool=pool, loaded=loaded)
            if joint and loaded:
                response.update(mode='joint', model_sha256=bundle['model_sha256'])
                if bundle.get('policy') == 'ppo256':
                    response['policy'] = 'ppo256'
                    response.update(architecture_fields(bundle))
            elif loaded:
                response.update(coach_sha256=bundle['digests'][0], shop_sha256=bundle['digests'][1],
                                profile=dict(bundle['coach']['profile']))
            if kind in ('status', 'load'):
                return response
            if not loaded:
                raise TrainingBusy('请先加载日本杯用时策略。')
            # A draft can change without advancing the room revision. The full body
            # identifies this read; one Future per region bounds memory across edits.
            key = json.dumps(body, sort_keys=True)
            pending = self._jc_reads.get(kind)
            owner = pending is None or pending[0] != key
            if owner:
                candidate = copy.deepcopy(self.game)
                ppo = joint and bundle.get('policy') == 'ppo256'
                room_policy = None
                if ppo and response.get('architecture') == ROOM_ARCHITECTURE:
                    from practice_room.advisor.jc_visible_room import room_policy_from_journal

                    _, records = self.journal.export_parts()
                    projected = room_policy_from_journal(records, self.game, game_id=self.game_id)
                    if projected['recent']:
                        room_policy = projected
                bought = not ppo and kind == 'skills' and candidate.turn in (48,60) and self._jc_mid_used()
                future = Future()
                self._jc_reads[kind] = (key, future)
            else:
                future = pending[1]
        if owner:
            try:
                data = (self._ppo_query(kind, body, candidate, bundle, room_policy=room_policy) if ppo else
                        self._jc_query(kind, body, candidate, bundle, bought, joint=joint))
                future.set_result(data)
            except Exception as exc:
                future.set_exception(exc)
                with self.lock:
                    if self._jc_reads.get(kind) == (key, future):
                        del self._jc_reads[kind]
        data = future.result()
        with self.lock:
            active_bundle = self._joint_bundle if joint else self._jc_bundle
            if self._check_jc_snapshot(body) != pool or active_bundle is not bundle:
                raise TrainingBusy('用时策略已重新加载，请重新查看。')
            data = copy.deepcopy(data)
        return dict(response, **data)

    def ppo_load(self, body):
        # Explicit loading changes only the advisor binding, never the Practice,
        # journal, revision or RNG. A bound PPO game keeps its original checkpoint.
        bundle = self._ppo_registry.load(body, _strict_json_loads)
        return self._bind_ppo(bundle)

    def ppo_load_npz(self, raw):
        return self._bind_ppo(self._ppo_registry.load_npz(raw))

    def _bind_ppo(self, bundle):
        with self.lock:
            eligible = self._jc_pool_eligible(self.game)
            if eligible:
                if not (self._joint_bundle and self._joint_bundle.get('policy') == 'ppo256'
                        and self._joint_bundle['game'] == self.game_id):
                    self._joint_bundle = dict(bundle, game=self.game_id)
                    self._jc_reads.clear()
            active = (self.game_version() if eligible and self._joint_bundle
                      and self._joint_bundle.get('policy') == 'ppo256'
                      and self._joint_bundle['game'] == self.game_id
                      and self._joint_bundle['model_sha256'] == bundle['model_sha256'] else None)
            return dict(status='ready', model_sha256=bundle['model_sha256'], active_game=active,
                        **architecture_fields(bundle))

    def _ppo_query(self, kind, body, game, bundle, *, room_policy=None):
        from practice_room.advisor.jc_ppo256_web import decision
        from practice_room.advisor import runner
        if game._race_pending():
            raise TrainingBusy('比赛结果待确认，请先确认当前比赛结果。')
        room_architecture = architecture_fields(bundle).get('architecture') == ROOM_ARCHITECTURE
        if kind == 'event':
            visible = game._event_view()
            if not visible or self._event_key(visible) != body['event_key']:
                raise TrainingBusy('当前事件已变化，请查看新事件。')
            if visible['automatic']:
                return dict(options=[], ranking=[], required_action=dict(route='/api/resolve-event'))
            if room_architecture:
                return self._room_ppo_query(kind, body, game, bundle, room_policy=room_policy)
            _, options = self._event_options(game, visible, quote_ratings=False)
            if len(options) == 1:
                result = dict(**body, options=options, ranking=[])
                if options[0]['selectable']:
                    result['required_action'] = dict(route='/api/event', choice=0)
                return result
            picked = decision(game, 'event', bundle)
            ranked = picked['ranked']
            legal = {row['id'] for row in options if row['selectable']}
            if (picked['choice'] not in legal or len(ranked) != len(legal)
                    or {row['id'] for row in ranked} != legal
                    or any(not math.isfinite(row['score']) for row in ranked)):
                raise ValueError('PPO 事件候选与当前可执行选项不一致。')
            return dict(**body, options=options, selected=picked['choice'], ranking=ranked)
        if game.pending_events:
            raise TrainingBusy('请先处理当前事件。')
        if room_architecture:
            return self._room_ppo_query(kind, body, game, bundle, room_policy=room_policy)
        if (conflict := runner._conflict(game)) is not None:
            if kind != 'turn':
                raise TrainingBusy('请先核对赛后奖励来源；回合建议提供离线策略的来源选择。')
            return dict(ranking=[], required_action=dict(route='/api/race-conflict',
                        turn=conflict['turn'], source='gamewith'))
        if kind == 'facility':
            self._replay_coach_draft(game, body['draft'])
            picked = decision(game, 'facility', bundle)
            steps = picked['choice']['steps']
            cost = sum(step['cost'] for step in steps)
            return dict(advice=dict(prefix=list(game.plan), steps=steps, finish=picked['choice']['finish'],
                        capacity=game.plan_space, used=game.plan_used, remaining=game.plan_space-game.plan_used,
                        cost=cost, remaining_after=game.plan_space-game.plan_used-cost,
                        selected=picked['selected'], records_considered=picked['count'], reason='按 PPO 网络概率采样。'))
        if kind == 'skills':
            if game.done or game.turn_in_progress or game.planning:
                raise TrainingBusy('当前阶段没有日本杯购物决策。')
            if not game.final_shop and game.turn not in (48, 60):
                return dict(advice=dict(status='wait', steps=[], points_before=game.skill_pt,
                            points_after=game.skill_pt, phase='midgame', reason='当前不是中途购物窗口。'))
            picked = decision(game, 'shop_final' if game.final_shop else 'shop_mid', bundle)
            choice = picked['choice']
            steps = ([dict(name=choice['name'], cost=choice['cost'], points_before=game.skill_pt,
                           points_after=game.skill_pt-choice['cost'])] if choice['action'] == 'buy' else [])
            return dict(advice=dict(choice, status='ready' if steps else 'wait', steps=steps,
                          points_after=game.skill_pt-choice['cost'], mode='joint', policy='ppo256',
                          phase='final_shop' if game.final_shop else 'midgame', selected=picked['selected'],
                          score=picked['score'], records_considered=picked['count'],
                          reason='逐项购买后重新比较。' if steps else 'PPO 建议结束当前购物窗口。'))
        if kind != 'turn':
            raise ValueError('未知的日本杯决策。')
        from practice_room.advisor.features import encode
        picked = decision(game, 'turn', bundle)
        members = {a['id']: a['members'] for a in encode(game)['actions']}
        ranking = [dict(row, members=members[row['id']]) for row in picked['ranked']]
        if set(members) != {r['id'] for r in ranking} or len(members) != len(ranking):
            raise ValueError('PPO 与当前行动不一致。')
        if 7 in members and (race := runner.optional_race(game)) is not None:
            next(row for row in ranking if row['id'] == 7)['race_id'] = race.race_id
        return dict(selected=picked['choice'], ranking=ranking)

    def _room_ppo_query(self, kind, body, game, bundle, *, room_policy=None):
        from practice_room.advisor.jc_ppo256_web import decision

        draft = None
        if kind == 'facility':
            draft = body['draft']
            self._replay_coach_draft(copy.deepcopy(game), draft)
        phase = kind
        if kind == 'skills':
            if not game.final_shop:
                raise TrainingBusy('中途购技请查看普通回合的行动建议。')
            phase = 'shop_final'
        picked = decision(game, phase, bundle, draft=draft, room_policy=room_policy)
        choice = picked['choice']
        selected = picked['selected']
        ranking = picked['ranked']
        if (len(ranking) != picked['count'] or not all(math.isfinite(row['score']) for row in ranking)
                or len({str(row['id']) for row in ranking}) != len(ranking)
                or not any(row['id'] == selected and row['choice'] == choice for row in ranking)):
            raise ValueError('练习房采样回执与当前候选不一致。')
        if kind == 'facility' and type(choice) is dict:
            tag = choice.get('room_action')
            if tag in ('plan_select', 'plan_finish') and draft:
                raise ValueError('设施单次选择需要空白页面草稿。')
            if tag == 'plan_finish' and not game.plan:
                raise ValueError('没有可确认的现有设施队列。')
        action = self._room_ppo_next_action(kind, choice, draft, body)
        if action.get('route') == '/api/evolve':
            evolution = game.evolution_view()
            if (action['body']['evolution_revision'] != evolution['revision']
                    or not any(row['target_id'] == action['body']['target_id'] and row['selectable'] is True
                               for row in evolution['candidates'])):
                raise TrainingBusy('进化候选已变化，请重新查看。')
        return dict(selected=selected, ranking=ranking,
                    room_choice=dict(id=selected, choice=choice, next_action=action))

    @staticmethod
    def _room_ppo_next_action(kind, choice, draft, snapshot):
        expected = dict(expected_game_id=snapshot['game_id'], expected_state_revision=snapshot['state_revision'])
        if type(choice) is int:
            if kind == 'event':
                return dict(route='/api/event', body=dict(choice=choice, **expected))
            if kind == 'turn' and 0 <= choice <= 9:
                return (dict(route='/api/friend-outing', body=expected) if choice == 9 else
                        dict(route='/api/action', body=dict(action=choice, **expected)))
        if type(choice) is not dict:
            raise ValueError('练习房动作类型无效。')
        tag = choice.get('room_action')
        if ((kind in ('turn', 'facility', 'skills') and tag == 'buy_skill')
                or (kind == 'skills' and choice.get('action') == 'buy')):
            return dict(route='/api/buy-skill', body=dict(name=choice['name']))
        if kind == 'skills':
            if tag == 'evolve_skill':
                return dict(route='/api/evolve', body=dict(target_id=choice['target_id'],
                            evolution_revision=choice['revision']))
            if choice.get('action') == 'finish':
                return dict(route='/api/finish-episode', body={})
        if kind == 'turn':
            if tag == 'race':
                return dict(route='/api/action', body=dict(action=7, race_id=choice['race_id'], **expected))
            if tag == 'clinic':
                return dict(route='/api/clinic', body=dict(target=choice['target'], **expected))
            if tag == 'race_reward_source':
                return dict(route='/api/race-conflict', body=dict(turn=choice['race_turn'], source=choice['source']))
        if kind == 'event':
            if tag == 'resolve_event':
                return dict(route='/api/resolve-event', body=expected)
            if tag == 'event_choice':
                return dict(route='/api/event', body=dict(choice=choice['index'], **expected))
        if kind == 'facility':
            if tag == 'plan_select':
                typ, branch, ticket = choice.get('type'), choice.get('branch'), choice.get('ticket')
                if (set(choice) != {'room_action', 'type', 'branch', 'ticket'}
                        or type(typ) is not int or not 0 <= typ <= 5 or type(branch) is not bool
                        or type(ticket) is not str or not ticket):
                    raise ValueError('单次设施候选无效。')
                return dict(route='/api/plan-submit', body=dict(choices=[dict(type=typ, branch=branch)]))
            if tag == 'plan_finish':
                return dict(route='/api/plan-submit', body=dict(choices=draft))
            if tag in ('plan_add', 'plan_replace', 'plan_move', 'plan_remove'):
                return dict(draft_edit={k: v for k, v in choice.items() if k != 'ticket'})
        raise ValueError('练习房动作没有当前阶段的公开入口。')

    def _jc_mid_used(self):
        # Read the original manual transaction ledger, including old-style single purchases.
        for raw in reversed(self.journal.export_parts()[1]):
            record = json.loads(raw)
            if record['before']['fields']['turn'] != self.game.turn:
                break
            if record['status'] == 'succeeded' and record['action']['route'] == '/api/buy-skill':
                return True
        return False

    @staticmethod
    def _joint_decision(game, stage, bundle):
        from practice_room.advisor.jc_joint_actions import episode_options

        if bundle['expanded']:
            from practice_room.advisor.jc_expanded_pool import registered_team_space

            options = episode_options(game, stage, team_space=registered_team_space())
        else:
            options = episode_options(game, stage)
        ranked = _rank_joint(bundle, stage, options)
        if not ranked:
            raise ValueError('当前停点没有联合模型可选方案。')
        best, score = ranked[0]
        rows = [dict(id=row['choice'], score=value) for row, value in ranked] if stage in ('turn', 'event') else []
        return dict(ranked=rows, count=len(ranked), selected=best['id'], choice=best['choice'], score=score, mode='joint')

    def _jc_query(self, kind, body, game, bundle, bought, *, joint=False):
        def decide(stage):
            if joint:
                return self._joint_decision(game, stage, bundle)
            from practice_room.advisor.jc_coach_runner import deployed_advice

            return deployed_advice(game, stage, bundle['coach'], bundle['shop'], pool=bundle['pool'])
        if kind == 'event':
            return self._event_ranking(body, candidate=game, coach_rank=lambda _: decide('event')['ranked'])
        if kind == 'facility':
            self._replay_coach_draft(game, body['draft'])
            decision = decide('facility')
            steps = decision['choice']['steps']
            cost = sum(step['cost'] for step in steps) if joint else decision['ranked'][0]['cost']
            return dict(advice=dict(prefix=list(game.plan), steps=steps, finish=decision['choice']['finish'],
                                    capacity=game.plan_space, used=game.plan_used, remaining=game.plan_space-game.plan_used,
                                    cost=cost, remaining_after=game.plan_space-game.plan_used-cost,
                                    records_considered=decision['count'] if joint else len(decision['ranked']),
                                    reason='按联合模型评分排序。' if joint else '按日本杯用时策略的候选偏好排序。'))
        if kind == 'skills':
            from practice_room.advisor.jc_shop import MID_TURNS
            if game.done or game.pending_events or game.turn_in_progress or game.planning or game._race_pending():
                raise TrainingBusy('当前阶段没有日本杯购物决策。')
            if not game.final_shop and (game.turn not in MID_TURNS or bought):
                reason = ('本回合已手动购买，继续选择回合行动。' if bought and game.turn in MID_TURNS else
                          '当前回合保留技能点。中途购物窗口为第 48、60 回合，终局可再比较方案。')
                return dict(advice=dict(status='wait',steps=[],points_before=game.skill_pt,points_after=game.skill_pt,
                                        phase='midgame',reason=reason))
            decision = decide('shop_final' if game.final_shop else 'shop_mid')
            advice = dict(decision['choice'], mode=decision['mode'])
            if joint:
                return dict(advice=dict(advice, phase='final_shop' if game.final_shop else 'midgame',
                                        selected=decision['selected'], score=decision['score'],
                                        records_considered=decision['count']))
            if game.final_shop:
                alternatives = advice.get('candidates', ())
                if (decision['mode'] != 'official' or advice.get('sample_count') != 36 or not alternatives
                        or any(c.get('sample_count') != 36 or not math.isfinite(c['mean_raw_seconds'])
                               for c in alternatives)
                        or advice.get('mean_raw_seconds') != min(c['mean_raw_seconds'] for c in alternatives)):
                    raise ValueError('终局候选缺少完整 36 场个人原始用时，无法发布购物建议。')
            if decision['mode'] == 'wait':
                advice['reason'] = '冻结的日本杯配置在此中期窗口保留技能点。'
            return dict(advice=advice)
        if kind != 'turn':
            raise ValueError('未知的日本杯决策。')
        from practice_room.advisor.features import encode
        from practice_room.advisor.runner import optional_race
        decision = decide('turn')
        members = {a['id']: a['members'] for a in encode(game)['actions']}
        ranking = [dict(id=r['id'],score=r['score'],members=members[r['id']]) for r in decision['ranked']]
        if set(members)!={r['id'] for r in ranking} or len(members)!=len(ranking):
            raise ValueError('用时策略与当前行动不一致。')
        if 7 in members and (race:=optional_race(game)) is not None:
            next(r for r in ranking if r['id']==7)['race_id']=race.race_id
        return dict(ranking=ranking)

    @staticmethod
    def _replay_coach_draft(game, draft):
        if (type(draft) is not list or len(draft)>6 or any(type(c) is not dict or set(c)!={'type','branch'}
                or type(c['type']) is not int or not 0<=c['type']<=5 or type(c['branch']) is not bool for c in draft)):
            raise ValueError('建设草稿无效。')
        for c in draft:
            game.choose_facility(c['type'], c['branch'])

    def game_version(self):
        with self.lock:
            return dict(game_id=self.game_id, state_revision=self.state_revision)


class ExclusiveHTTPServer(ThreadingHTTPServer):
    # Windows 上 SO_REUSEADDR 允许同地址重复监听，必须在 bind 前使用独占标志。
    allow_reuse_address = False

    def companion_game_version(self):
        with self._companion_lock:
            return self._companion[2].game_version() if self._companion is not None else None

    def user_island_port(self, selection=None):
        with self._companion_lock:
            if self._companion_closed:
                raise ValueError('练习房正在关闭。')
            if self._companion is None:
                if selection and (selection['expected_game_id'] is not None
                                  or selection['expected_state_revision'] is not None):
                    raise TrainingBusy('用户练习房已变更，请刷新后重新选择。')
                room = UserIslandRoom(deck=selection['deck'] if selection else None,
                                      coach_setup=selection.get('coach_setup') if selection else None,
                                      joint_setup=selection.get('joint_setup') if selection else None,
                                      pool_preferences=self.pool_preferences, ppo_registry=self.ppo_registry,
                                      character_preferences=self.character_preferences)
                child = create_server(0, room, classic_joint=self.pool_preferences is None,
                                      ppo_registry=self.ppo_registry, character_preferences=self.character_preferences)
                thread = threading.Thread(target=child.serve_forever, daemon=True)
                try:
                    thread.start()
                except BaseException:
                    child.server_close()
                    raise
                self._companion = child, thread, room
            elif selection is not None:
                if selection['expected_game_id'] is None and selection['expected_state_revision'] is None:
                    raise TrainingBusy('用户练习房已经开局，请刷新后重新选择。')
                self._companion[2].dispatch('/api/reset', selection)
            return self._companion[0].server_port

    def configure_room_ownership(self, room):
        # Only an explicitly transferred room is closed by this server.
        self._owned_room = room
        self._room_close_lock = threading.Lock()
        self._request_gate = threading.Lock()
        self._closing_room = False
        self.daemon_threads = False

    def process_request(self, request, client_address):
        if not hasattr(self, '_request_gate'):
            return super().process_request(request, client_address)
        with self._request_gate:
            if self._closing_room:
                self.shutdown_request(request)
                return
            super().process_request(request, client_address)

    def server_close(self):
        if hasattr(self, '_companion_lock'):
            with self._companion_lock:
                self._companion_closed = True
                companion, self._companion = self._companion, None
            if companion is not None:
                child, thread, _ = companion
                child.shutdown()
                thread.join()
                child.server_close()
        if not hasattr(self, '_room_close_lock'):
            return super().server_close()
        # Call shutdown() from another thread, join serve_forever, then close.
        # The gate also prevents a late accepted request from racing room.close().
        with self._room_close_lock:
            with self._request_gate:
                self._closing_room = True
            super().server_close()  # joins all non-daemon request handlers
            room, self._owned_room = self._owned_room, None
            if room is not None:
                room.close()

    def server_bind(self):
        if sys.platform == 'win32':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def create_server(port=8765, room=None, *, fixed_origin=False, close_room=False,
                  public_id=None, durable=False, pool_preferences_dir=None, classic_joint=False, ppo_registry=None,
                  character_preferences=None):
    """Create a loopback server. Existing injected rooms remain caller-owned.

    fixed_origin disables the legacy 8765 -> 8766 fallback. To transfer an
    injected room, pass close_room=True; ownership transfers only on success.
    Stop serve_forever with shutdown(), join its thread, then server_close().
    On close the server drains handlers before calling the transferred close().
    A launcher may provide an independent public_id (32 lowercase hex digits)
    and durable flag. Derive the ID from a trusted store ID with a separate
    domain, or generate it independently; never pass a credential as the ID.
    These values are public identifiers, not proof of identity.
    Isolated tests can inject a local preference directory or explicitly use the first-stage joint pool.
    """
    if close_room and room is not None and not room:
        raise ValueError('cannot transfer ownership of a false-valued room')
    room = room or Room()
    from practice_room.advisor.jc_ppo256_web import Registry, MAX_REQUEST_BYTES, npz_request_limit
    ppo_registry = (ppo_registry if ppo_registry is not None else
                    room._ppo_registry if isinstance(room, UserIslandRoom) else Registry())
    if isinstance(room, UserIslandRoom):
        room._ppo_registry = ppo_registry
    from practice_room.advisor.jc_expanded_pool import PoolConflict, PoolPreferences

    preferences = None
    if not classic_joint:
        if isinstance(room, UserIslandRoom) and pool_preferences_dir is None:
            preferences = room._pool_preferences
        if preferences is None:
            preferences = PoolPreferences(pool_preferences_dir)
        if isinstance(room, UserIslandRoom):
            room._pool_preferences = preferences
    if character_preferences is None:
        if isinstance(room, UserIslandRoom) and pool_preferences_dir is None:
            character_preferences = room._character_preferences
        else:
            character_preferences = CharacterPreferences(pool_preferences_dir)
    if isinstance(room, UserIslandRoom):
        room._character_preferences = character_preferences
    if fixed_origin and (type(port) is not int or not 1 <= port <= 65535):
        raise ValueError('fixed_origin requires a fixed port between 1 and 65535')
    if close_room and not callable(getattr(room, 'close', None)):
        raise TypeError('close_room requires a room with close()')
    if type(durable) is not bool:
        raise ValueError('durable must be a bool')
    if public_id is not None:
        token = getattr(room, 'token', None)
        if (type(public_id) is not str or re.fullmatch(r'[0-9a-f]{32}', public_id) is None
                or (type(token) is str and token and token in public_id)):
            raise ValueError('public_id must be an independent 32-digit lowercase hex ID')

    # Public, independent identity for this memory server lifecycle; never a credential.
    memory_instance_id = secrets.token_hex(16) if not durable else None

    operation_api = (durable and callable(getattr(room, 'execute', None))
                     and callable(getattr(room, 'operation_status', None)))

    class ResponseWriteError(Exception):
        pass

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def reply(self, status, body, mime='application/json; charset=utf-8'):
            try:
                raw = (json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
                       if mime.startswith('application/json') else body.encode('utf-8'))
            except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
                status, mime, raw = 500, 'application/json; charset=utf-8', _JSON_RESPONSE_ERROR
            try:
                self.send_response(status)
                self.send_header('Content-Type',mime)
                self.send_header('Content-Length',str(len(raw)))
                self.send_header('Cache-Control','no-store')
                self.send_header('X-Content-Type-Options','nosniff')
                self.send_header('Referrer-Policy','no-referrer')
                self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True
            except Exception as exc:
                raise ResponseWriteError('HTTP response write failed') from exc

        def valid_host(self):
            return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

        def do_GET(self):
            if not self.valid_host():
                self.reply(403,dict(error='请使用终端打印的127.0.0.1地址。')); return
            if self.path in ('/','/index.html'):
                if isinstance(room, UserIslandRoom):
                    page = render_practice_page(room.token, user_cards=room.game._config().values['card_instances'])
                else:
                    page = render_practice_page(room.token)
                self.reply(200, page, 'text/html; charset=utf-8')
            elif self.path == '/api/user-deck-pool':
                try:
                    pool = (room.manual_deck_pool() if isinstance(room, UserIslandRoom) else
                            dict(user_deck_pool(), active_game=self.server.companion_game_version()))
                except (OSError, KeyError, ValueError, TypeError):
                    self.reply(409, dict(error='用户牌组资料不可用。'))
                    return
                self.reply(200, pool)
            elif self.path == '/api/state':
                try:
                    state = room.state()
                except Exception:
                    self.reply(500,dict(error='状态生成失败，请检查当前练习记录。'))
                    return
                self.reply(200,state)
            elif self.path in ('/api/presentation-zh', '/api/advisor-facility', '/api/advisor-skills',
                               '/api/japan-cup-finish', '/api/jc-coach-turn', '/api/jc-coach-event',
                               '/api/jc-coach-facility', '/api/jc-coach-skills', '/api/jc-deck-trial',
                               '/api/jc-pool-advice', '/api/jc-deck-select', '/api/jc-joint-deck',
                               '/api/jc-expanded-pool', '/api/jc-character-pool', '/api/jc-room256-deck-pool'):
                origin = self.headers.get('Origin')
                allowed = f'http://127.0.0.1:{self.server.server_port}'
                if ((origin and origin != allowed) or
                        not hmac.compare_digest(self.headers.get('X-Room-Token',''), room.token)):
                    self.reply(403,dict(error='请刷新本地练习房页面。')); return
                if (self.headers.get('Content-Length') not in (None, '0')
                        or self.headers.get('Transfer-Encoding') is not None):
                    self.close_connection = True
                    self.reply(400,dict(error='显示查询不接受请求正文。')); return
                if self.path != '/api/presentation-zh':
                    if self.path == '/api/jc-room256-deck-pool':
                        try:
                            snapshot = preferences.read() if preferences is not None else None
                            result = room_deck_pool(_joint_team_space(snapshot),
                                                    user_deck_pool(expanded=snapshot is not None),
                                                    snapshot.revision if snapshot is not None else None)
                        except (OSError, ValueError, KeyError, TypeError):
                            self.reply(409, dict(error='练习房当前卡池或等级资料不可用。')); return
                        self.reply(200, result); return
                    if self.path == '/api/jc-character-pool':
                        try:
                            result = character_preferences.read().public()
                        except (OSError, ValueError):
                            self.reply(409, dict(error='本机马娘设置暂不可用，请核对设置文件。')); return
                        self.reply(200, result); return
                    if self.path == '/api/jc-expanded-pool':
                        try:
                            result = (preferences.read().public() if preferences is not None else
                                      dict(user_deck_pool(), pool_mode='classic'))
                            result['active_game'] = (room.game_version() if isinstance(room, UserIslandRoom)
                                                     else self.server.companion_game_version())
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            self.reply(409, dict(error=str(exc) if isinstance(exc, ValueError)
                                                 else '扩展卡池或本机偏好暂不可用。')); return
                        self.reply(200, result); return
                    if self.path == '/api/jc-deck-trial':
                        try:
                            result = _locked_trial_summary()
                        except (OSError, ValueError, ImportError, TypeError, KeyError):
                            result = dict(status='unavailable', reason='现有卡池配卡试验报告尚未就绪。')
                        self.reply(200,result); return
                    if (self.path not in ('/api/jc-deck-select', '/api/jc-joint-deck')
                            and (not isinstance(room, UserIslandRoom) or durable)):
                        self.reply(404, dict(error='当前房间不提供六卡建议。')); return
                    try:
                        raw = self.headers.get('X-Advisor-Snapshot', '')
                        if len(raw) > 1024:
                            raise ValueError('局面标识过长。')
                        body = _strict_json_loads(raw)
                        if type(body) is not dict:
                            raise ValueError('请提供当前局面标识。')
                        if self.path == '/api/jc-deck-select':
                            with character_preferences.admission():
                                result = _select_coach_deck(body)
                        elif self.path == '/api/jc-joint-deck':
                            session = None
                            if 'model_sha256' in body:
                                session = (room.game_version() if isinstance(room, UserIslandRoom) else
                                           self.server.companion_game_version() or ppo_registry.opening_session)
                            with character_preferences.admission():
                                snapshot = preferences.read() if preferences is not None else None
                                if snapshot is not None:
                                    _check_pool_revision(body.pop('pool_revision', None), snapshot.revision)
                                bundle = (ppo_registry.get(body.pop('model_sha256')) if 'model_sha256' in body
                                          else _load_joint_bundle())
                                result = _joint_deck(body, bundle, snapshot, session=session)
                        elif self.path == '/api/japan-cup-finish':
                            result = room.japan_cup_finish(body)
                        elif self.path == '/api/jc-pool-advice':
                            result = room.pool_advice(body)
                        elif self.path.startswith('/api/jc-coach-'):
                            result = room.jc_coach(self.path.removeprefix('/api/jc-coach-'),body)
                        else:
                            result = room.advisor(self.path, body)
                    except TrainingBusy as exc:
                        self.reply(409, dict(error=str(exc))); return
                    except (ValueError, TypeError) as exc:
                        self.reply(400, dict(error=str(exc))); return
                    except Exception:
                        self.reply(500, dict(error='当前建议无法计算，请核对本地练习资料。')); return
                    self.reply(200, result)
                    return
                try:
                    presentation = room.dispatch('/api/presentation-zh', {})
                except Exception:
                    self.reply(500,dict(error='显示投影生成失败，请核对当前练习状态。')); return
                self.reply(200,presentation)
            elif self.path == '/api/room-info':
                origin = self.headers.get('Origin')
                allowed = f'http://127.0.0.1:{self.server.server_port}'
                if ((origin and origin != allowed) or
                        not hmac.compare_digest(self.headers.get('X-Room-Token',''), room.token)):
                    self.reply(403,dict(error='请刷新本地练习房页面。')); return
                if (durable and public_id is None) or (public_id and room.token and room.token in public_id):
                    self.reply(404,dict(error='房间信息不可用。')); return
                info = dict(durable=durable, storage_id=public_id)
                if not durable:
                    if room.token and room.token in memory_instance_id:
                        self.reply(404, dict(error='房间信息不可用。')); return
                    info['memory_instance_id'] = memory_instance_id
                # Dynamic forwarding wrappers expose these attributes with getattr.
                # Fail closed if the V3 coordinator has not actually been installed.
                if durable:
                    version = getattr(getattr(room, 'store', None), 'schema_version', None)
                    if type(version) is int and version in (2, 3):
                        coordinator = False
                        if version == 3 and isinstance(getattr(room, '_training_records', None), dict):
                            try:
                                from practice_room.application import durable_training
                                coordinator = callable(getattr(durable_training, 'dispatch', None))
                            except ImportError:
                                pass
                        info['storage_training'] = dict(schema='practice-storage-training.v1',
                            version=version, persistent_training=coordinator)
                if operation_api:
                    info['durable_operation_api'] = True
                self.reply(200, info)
            elif self.path == '/api/train-progress':
                self.reply(200,room.training_status())
            else:
                self.reply(404,dict(error='没有这个页面。'))

        def operation_request(self, body):
            execute = self.path == '/api/operation/execute'
            keys = ({'operation_id', 'expected_game_id', 'revision', 'route', 'body'}
                    if execute else {'operation_id'})
            if (set(body) != keys or not _valid_operation_id(body.get('operation_id'))
                    or _contains_secret(body, room.token)):
                self.reply(400, dict(error='操作请求格式无效。')); return
            if execute:
                route, nested = body['route'], body['body']
                if (not _valid_operation_id(body['expected_game_id'])
                        or type(body['revision']) is not int or body['revision'] < 0
                        or type(route) is not str or route not in _OPERATION_ROUTES
                        or type(nested) is not dict
                        or not nested.keys() <= Room._REQUEST_FIELDS[route]):
                    self.reply(400, dict(error='操作请求格式无效。')); return
                if route == '/api/plan-submit':
                    choices = nested.get('choices')
                    if (type(choices) is not list or len(choices) > 6 or
                            any(type(c) is not dict or set(c) != {'type', 'branch'}
                                or type(c['type']) is not int or type(c['branch']) is not bool
                                for c in choices)):
                        self.reply(400, dict(error='操作请求格式无效。')); return
                if route == '/api/clinic':
                    from practice_room.training import CLINIC_LAZY_IDENTITIES
                    if (set(nested) != {'target', 'expected_game_id', 'expected_state_revision'}
                            or type(nested['target']) is not str or nested['target'] not in CLINIC_LAZY_IDENTITIES
                            or nested['expected_game_id'] != body['expected_game_id']
                            or type(nested['expected_state_revision']) is not int
                            or nested['expected_state_revision'] != body['revision']):
                        self.reply(400, dict(error='操作请求格式无效。')); return
            method = getattr(room, 'execute' if execute else 'operation_status', None)
            if not callable(method):
                self.reply(501, dict(error='房间不支持稳定操作协议。')); return
            try:
                if execute:
                    result = method(route, nested, operation_id=body['operation_id'],
                                    expected_game_id=body['expected_game_id'],
                                    expected_revision=body['revision'])
                else:
                    result = method(body['operation_id'])
                if _contains_secret(result, room.token):
                    raise ValueError('unsafe response')
            except Exception:
                # A failure may occur after commit. Never replay or claim failure.
                self.reply(503, dict(error='操作状态未知，请使用操作ID查询。', status='unknown'))
                return
            self.reply(200, result)

        def npz_request(self, origin, allowed):
            # Binary checkpoints are large: authenticate before reading any bytes.
            # Close after every NPZ request so unread/rejected bytes cannot be reused.
            self.close_connection = True
            if (not self.valid_host() or (origin and origin != allowed)
                    or not hmac.compare_digest(self.headers.get('X-Room-Token',''), room.token)):
                self.reply(403, dict(error='请刷新本地练习房页面。')); return
            if self.headers.get('Transfer-Encoding') is not None:
                self.reply(413, dict(error='NPZ 上传不接受传输编码。')); return
            if self.headers.get('Content-Encoding') is not None:
                raise ValueError('NPZ 上传不接受内容压缩或编码。')
            lengths = self.headers.get_all('Content-Length', [])
            if len(lengths) != 1 or re.fullmatch(r'[0-9]+', lengths[0]) is None:
                raise ValueError('NPZ 上传需要唯一有效的 Content-Length。')
            length = int(lengths[0])
            if length > npz_request_limit():
                self.reply(413, dict(error='NPZ 权重超出大小限制。')); return
            if not length:
                raise ValueError('NPZ 权重不能为空。')
            if not ppo_registry.upload_lock.acquire(blocking=False):
                raise TrainingBusy('另一份 NPZ 正在加载，请稍后重试。')
            try:
                self.connection.settimeout(30)
                try:
                    raw = self.rfile.read(length)
                except (TimeoutError, OSError) as exc:
                    raise ValueError('NPZ 请求正文不完整或读取超时。') from exc
                if len(raw) != length:
                    raise ValueError('NPZ 请求正文不完整。')
                if isinstance(room, UserIslandRoom) and not durable:
                    result = room.ppo_load_npz(raw)
                else:
                    bundle = ppo_registry.load_npz(raw)
                    result = dict(status='ready', model_sha256=bundle['model_sha256'], active_game=None,
                                  **architecture_fields(bundle))
                self.reply(200, result)
            finally:
                ppo_registry.upload_lock.release()

        def do_POST(self):
            origin = self.headers.get('Origin')
            allowed = f'http://127.0.0.1:{self.server.server_port}'
            try:
                if (self.path == '/api/jc-ppo256-load'
                        and self.headers.get_content_type() == 'application/x-npz'):
                    self.npz_request(origin, allowed)
                    return
                length = int(self.headers.get('Content-Length','0'))
                max_length = MAX_REQUEST_BYTES if self.path == '/api/jc-ppo256-load' else 16384
                if length < 0 or length > max_length or self.headers.get('Transfer-Encoding'):
                    self.reply(413,dict(error='请求正文超出限制或使用了不支持的编码。')); return
                # 即使鉴权失败也先读完有界正文，避免 Windows 因未读数据重置403。
                self.connection.settimeout(3)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError('请求正文不完整。')
                if (not self.valid_host() or (origin and origin != allowed)
                        or not hmac.compare_digest(self.headers.get('X-Room-Token',''),room.token)):
                    self.reply(403,dict(error='请刷新本地练习房页面。')); return
                if not length or self.headers.get_content_type() != 'application/json':
                    raise ValueError('请求格式无效。')
                if self.path == '/api/jc-ppo256-load':
                    if self.headers.get('Content-Encoding') is not None:
                        raise ValueError('PPO 加载仅支持 UTF-8 JSON，不接受内容编码。')
                    raw = raw.decode('utf-8', errors='strict')
                body = _strict_json_loads(raw)
                if type(body) is not dict:
                    raise ValueError('请求应为对象。')
                if self.path == '/api/jc-ppo256-load':
                    if isinstance(room, UserIslandRoom) and not durable:
                        result = room.ppo_load(body)
                    else:
                        bundle = ppo_registry.load(body, _strict_json_loads)
                        result = dict(status='ready', model_sha256=bundle['model_sha256'],
                                      active_game=None)
                    self.reply(200, result); return
                if self.path == '/api/jc-character-pool':
                    if set(body) != {'revision', 'character_id', 'enabled'}:
                        raise ValueError('马娘设置操作无效。')
                    try:
                        result = character_preferences.change(**body).public()
                    except CharacterConflict as exc:
                        self.reply(409, dict(error=str(exc))); return
                    except OSError:
                        self.reply(409, dict(error='无法保存本机马娘设置。')); return
                    self.reply(200, result); return
                if self.path == '/api/jc-expanded-pool':
                    if preferences is None:
                        self.reply(404, dict(error='当前测试房使用第一阶段卡池。')); return
                    if set(body) != {'revision', 'card_id', 'level', 'action'}:
                        raise ValueError('卡池设置操作无效。')
                    try:
                        result = preferences.change(**body).public()
                    except PoolConflict as exc:
                        self.reply(409, dict(error=str(exc))); return
                    except OSError:
                        self.reply(409, dict(error='无法保存本机卡池设置。')); return
                    self.reply(200, result)
                    return
                if self.path in ('/api/advisor-load', '/api/advisor-rank',
                                 '/api/advisor-status', '/api/advisor-event',
                                 '/api/jc-coach-load', '/api/jc-coach-status'):
                    if not isinstance(room, UserIslandRoom) or durable:
                        self.reply(404, dict(error='当前房间不提供六卡建议。')); return
                    result = (room.jc_coach(self.path.removeprefix('/api/jc-coach-'),body)
                              if self.path.startswith('/api/jc-coach-') else room.advisor(self.path, body))
                    self.reply(200, result)
                    return
                if self.path == '/api/open-user-island':
                    if isinstance(room, UserIslandRoom) or body.get('preset_id') != USER_PRESET:
                        raise ValueError('用户牌组选择无效。')
                    selection = {k: v for k, v in body.items() if k != 'preset_id'}
                    required = {'deck', 'expected_game_id', 'expected_state_revision'}
                    if selection and (set(selection) not in (required, required | {'coach_setup'}, required | {'joint_setup'})
                                      or type(selection['deck']) is not list):
                        raise ValueError('新开用户练习局须指定牌组、当前局和版本。')
                    if 'coach_setup' in selection and type(selection['coach_setup']) is not list:
                        raise ValueError('智能配卡开局参数无效。')
                    if 'joint_setup' in selection and type(selection['joint_setup']) is not dict:
                        raise ValueError('联合配卡开局参数无效。')
                    try:
                        port = self.server.user_island_port(selection or None)
                    except (OSError, KeyError):
                        self.reply(409, dict(error='用户牌组资料或房间不可用，未开局。'))
                        return
                    self.reply(200, dict(port=port, preset_id=USER_PRESET))
                    return
                if self.path in ('/api/operation/execute', '/api/operation/status'):
                    self.operation_request(body)
                    return
                if self.path in ('/api/skill-plan', '/api/skill-spend', '/api/skill-status',
                                 '/api/skill-cancel', '/api/race-start', '/api/race-retry'):
                    self.reply(404, dict(error='没有这个操作。')); return
                if operation_api:
                    if self.path in _OPERATION_ROUTES:
                        self.reply(409, dict(error='请使用稳定操作接口提交变更。')); return
                    if self.path not in _QUERY_ROUTES and self.path not in _TRAINING_ROUTES:
                        self.reply(404, dict(error='没有这个操作。')); return
                try:
                    response = room.dispatch(self.path,body)
                except RequestFieldsError:
                    if self.path == '/api/history-zh':
                        from practice_room.presentation.history_query import HistoryRequestError
                        if not isinstance(sys.exception(), HistoryRequestError):
                            self.reply(500, dict(error='历史记录读取失败，请检查当前练习记录。'))
                            return
                    self.reply(400, dict(error='请求包含不支持的字段。'))
                    return
                except (ValueError, TypeError) as exc:
                    if self.path == '/api/history-zh':
                        self.reply(500, dict(error='历史记录读取失败，请检查当前练习记录。'))
                        return
                    if self.path == '/api/state':
                        self.reply(500,dict(error='状态生成失败，请检查当前练习记录。'))
                        return
                    if not is_traced_action(self.path):
                        raise
                    public = public_action_error(exc)
                    if public is None:
                        self.reply(500, dict(error='练习计算发生内部错误；本次操作未提交。'))
                    else:
                        self.reply(400, dict(error=public))
                    return
                self.reply(200,response)
            except ResponseWriteError:
                raise
            except StrictJSONError:
                self.reply(400,dict(error='请求正文必须是无重复键且不含非有限数的有效 JSON。'))
            except RaceResponseEncodingError as exc:
                self.reply(500,dict(error='比赛响应无法安全编码；本次操作未提交，请查询动作状态。',
                                    race_action=exc.race_action))
            except RaceInputError as exc:
                public = ('比赛动作ID或局标识无效。', '比赛动作查询或取消格式无效。', '比赛动作ID已绑定其他练习局。')
                if len(exc.args) == 1 and type(exc.args[0]) is str and exc.args[0] in public:
                    self.reply(400,dict(error=exc.args[0]))
                else:
                    self.reply(500,dict(error='比赛请求处理失败，请查询动作状态。'))
            except EventRequestConflict as exc:
                self.reply(409, dict(error=str(exc), conflict='event_state'))
            except TraceUnavailable as exc:
                self.reply(409,dict(error=str(exc)))
            except TrainingBusy as exc:
                self.reply(409,dict(error=str(exc)))
            except (ValueError,TypeError) as exc:
                self.reply(400,dict(error=str(exc)))
            except Exception as exc:
                if self.path == '/api/state':
                    self.reply(500,dict(error='状态生成失败，请检查当前练习记录。'))
                elif is_traced_action(self.path):
                    self.reply(500,dict(error='练习请求未完成，请查询当前状态和记录后再操作。'))
                else:
                    self.reply(500,dict(error=str(exc) if self.path == '/api/train' else '练习计算未完成。请查看来源文件是否仍在。'))
                    import traceback
                    traceback.print_exc()

    # port=0仅用于测试临时回环端口。正式默认8765，被占用仅尝试8766。
    try:
        server = ExclusiveHTTPServer(('127.0.0.1',port),Handler)
    except OSError as exc:
        # Windows 的独占绑定遇到已有监听时可能报告 WSAEADDRINUSE 或 WSAEACCES。
        if fixed_origin or port != DEFAULT_PORT or (exc.errno not in (errno.EADDRINUSE,10048,10013) and getattr(exc,'winerror',None) not in (10048,10013)):
            raise
        server = ExclusiveHTTPServer(('127.0.0.1',FALLBACK_PORT),Handler)
    server._companion_lock = threading.Lock()
    server._companion = None
    server._companion_closed = False
    server.pool_preferences = preferences
    server.character_preferences = character_preferences
    server.ppo_registry = ppo_registry
    if close_room:
        server.configure_room_ownership(room)
    return server


def main():
    parser = argparse.ArgumentParser(description='启动离线练习房。Ctrl+C关闭。')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--pool_preferences_dir', type=Path, default=None)
    args = parser.parse_args()
    server = create_server(args.port, Room(episode_behavior=CURRENT_EPISODE_BEHAVIOR),
                           pool_preferences_dir=args.pool_preferences_dir)
    print(f'练习房已打开：http://127.0.0.1:{server.server_port}/',flush=True)
    print('没有连接游戏。关闭本窗口或按Ctrl+C停止。权重仅保存在本次进程内。',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
