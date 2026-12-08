"""Offline room session and compatibility dispatch for existing route names."""

import copy
import math
import random
import secrets
import threading
from dataclasses import asdict

import optional_races
from engine import Practice
from practice_journal import PracticeJournal
from train_demo import TinyPolicy
from practice_room.training import CLINIC_LAZY_IDENTITIES
from practice_room.presentation.event_display import event_display
from practice_room.content.user_island import deck_selection, user_island_content

from . import manual, recovery, training
from practice_room.unified_config import PRESET as UNIFIED_PRESET, RULES as UNIFIED_RULES
from .errors import EventRequestConflict, RequestFieldsError, TrainingBusy
from .transaction import validate_response


MAX_SEED = (1 << 32) - 1
PRACTICE_JOURNAL_MAX_BYTES = 64 * 1024 * 1024
_CURRENT_REPORT = object()
RULES_PRESET = 'island-rules-practice-v1'
_RESET_PRESETS = ('current-practice', 'chrono-stories-practice-v1', RULES_PRESET)


class Room:
    """Own one offline session and serialize commands, queries and publication."""

    # Compatibility seams used by offline callers and fault injection.
    _perform_action = staticmethod(manual.perform_action)

    # Reject unknown fields before starting a transaction or writing a journal.
    # In particular, race recovery identifiers are not runner configuration.
    _REQUEST_FIELDS = {
        '/api/action': frozenset(('action', 'race_id')),
        '/api/race-conflict': frozenset(('turn', 'source')),
        '/api/event': frozenset(('choice', 'expected_game_id', 'expected_state_revision')),
        '/api/clinic': frozenset(('target', 'expected_game_id', 'expected_state_revision')),
        '/api/resolve-event': frozenset(('expected_game_id', 'expected_state_revision')), '/api/friend-outing': frozenset(),
        '/api/buy-skill': frozenset(('name', 'purchase_id', 'game_id')),
        '/api/skill-purchase-status': frozenset(('purchase_id', 'game_id')), '/api/finish-episode': frozenset(),
        '/api/build': frozenset(('type', 'branch')), '/api/recommend': frozenset(),
        '/api/finish-plan': frozenset(), '/api/auto-step': frozenset(('expected_game_id', 'expected_state_revision')),
        '/api/reset': frozenset(('seed', 'affinity', 'race_conflict_source', 'ending_rule', 'preset_id',
                                 'laziness_training_enabled', 'laziness_refusal_probability',
                                 'clinic_enabled', 'clinic_success_probability')),
        '/api/train': frozenset(('job_id', 'episodes', 'event_policy')),
        '/api/train-resolve': frozenset(('job_id',)),
        '/api/training-episode': frozenset(('episode',)),
        '/api/plan-status': frozenset(('id', 'game_id')),
        '/api/plan-cancel': frozenset(('id', 'game_id')),
        '/api/plan-submit': frozenset(('id', 'game_id', 'choices')),
        '/api/race-status': frozenset(('action_id', 'game_id')),
        '/api/race-cancel': frozenset(('action_id', 'game_id')),
        '/api/race-accept': frozenset(('action_id', 'game_id', 'race_id', 'expected_attempt_version')),
        '/api/evolve': frozenset(('action_id', 'game_id', 'state_revision', 'evolution_revision', 'target_id')),
        '/api/evolution-status': frozenset(('action_id', 'game_id')),
        '/api/trace': frozenset(), '/api/trace-export': frozenset(), '/api/state': frozenset(),
        '/api/presentation-zh': frozenset(),
        '/api/history-zh': frozenset(('record_index',)),
    }

    # Set only by the dedicated in-memory room subclass.
    manual_preset = None

    def __init__(self, *, configuration_version=3, episode_behavior=None, content=None):
        if type(configuration_version) is not int or configuration_version not in (1, 2, 3):
            raise ValueError('unsupported practice configuration version')
        if episode_behavior is not None and configuration_version != 3:
            raise ValueError('episode behavior requires unified practice configuration')
        self.configuration_version = configuration_version
        # Set only by the owning entry point; reset never takes this from a request.
        self._episode_behavior = episode_behavior
        self.lock = threading.RLock()
        self.progress = training.initial_progress()
        self.started_at = None
        self.training_jobs = {}
        self.report_job_id = None
        self.game = Practice(secrets.randbits(32), race_conflict_source=None, content=content,
                             preset_id=self.manual_preset or (UNIFIED_PRESET if configuration_version == 3 else None),
                             episode_behavior=episode_behavior)
        self.game_id = secrets.token_urlsafe(18)
        self.state_revision = 0
        self.journal = PracticeJournal(self.game, game_id=self.game_id, origin='offline_recording',
                                       max_bytes=PRACTICE_JOURNAL_MAX_BYTES)
        self.skill_purchases = {}
        self.plan_submissions = {}
        self.race_actions = {}
        self.evolution_actions = {}
        self.model = None if self.manual_preset else TinyPolicy(101)
        if configuration_version == 3 and not self.manual_preset:
            from practice_room.policies.unified import UnifiedTinyPolicy
            self.model = UnifiedTinyPolicy(101)
        self.report = None
        self.token = secrets.token_urlsafe(24)
        self.auto_rng = random.Random(self.game.seed + 200000)
        self.auto_considered = set()

    def _network_training_disabled(self):
        # Historical and durable room instances can lack this memory-room binding.
        return self.manual_preset is not None or getattr(self, '_episode_behavior', None) is not None

    def dispatch(self, route, body):
        if self.manual_preset and route == '/api/auto-step':
            raise TrainingBusy('用户牌组仅支持手动练习。')
        if route == '/api/history-zh':
            from practice_room.presentation.history_query import validate_history_request
            validate_history_request(body)
        # The trainer cannot reproduce this behavior; resolving an ID can also write.
        if route in ('/api/train', '/api/train-resolve') and self._network_training_disabled():
            raise TrainingBusy('当前练习房的规则版本暂不支持网络训练或任务恢复。')
        allowed = self._REQUEST_FIELDS.get(route)
        if allowed is not None:
            if type(body) is not dict or not body.keys() <= allowed:
                raise RequestFieldsError('请求包含不支持的字段。')
            choices = body.get('choices') if route == '/api/plan-submit' else None
            if type(choices) is list and any(type(c) is dict and not c.keys() <= {'type', 'branch'}
                                             for c in choices):
                raise RequestFieldsError('请求包含不支持的字段。')
        if route == '/api/train':
            return training.run(self, body)
        with self.lock:
            return self._dispatch_locked(route, body)

    def _dispatch_locked(self, route, body):
        if route == '/api/history-zh':
            from practice_room.presentation.history_query import history_record_presentation
            return history_record_presentation(self.journal, game_id=self.game_id,
                                               record_index=body['record_index'])
        if route == '/api/presentation-zh':
            from practice_room.presentation.current_event import current_event_presentation
            return current_event_presentation(self.game, game_id=self.game_id,
                                              state_revision=self.state_revision)
        if route in ('/api/evolve', '/api/evolution-status'):
            return recovery.evolution_locked(self, route, body)
        if manual.is_traced_action(route) or route in (
            '/api/reset', '/api/plan-submit', '/api/race-accept', '/api/plan-cancel', '/api/race-cancel',
        ):
            self._require_no_unresolved_evolution_locked()
        if route in ('/api/event', '/api/resolve-event', '/api/auto-step', '/api/clinic'):
            keys = {'expected_game_id', 'expected_state_revision'} | ({'choice'} if route == '/api/event' else {'target'} if route == '/api/clinic' else set())
            if (set(body) != keys or type(body.get('expected_game_id')) is not str
                    or type(body.get('expected_state_revision')) is not int
                    or body['expected_state_revision'] < 0):
                raise EventRequestConflict('事件请求缺少有效的局标识或状态版本，请刷新后重新核对。')
            if body['expected_game_id'] != self.game_id or body['expected_state_revision'] != self.state_revision:
                raise EventRequestConflict('练习局或状态版本已变化，请刷新后重新核对。')
            body = {k: v for k, v in body.items() if k not in ('expected_game_id', 'expected_state_revision')}
            if route == '/api/clinic' and (type(body['target']) is not str or body['target'] not in CLINIC_LAZY_IDENTITIES):
                raise RequestFieldsError('医疗目标无效。')
        if route == '/api/skill-purchase-status' or (route == '/api/buy-skill' and ('purchase_id' in body or 'game_id' in body)):
            return manual.skill_purchase_locked(self, route, body)
        if (self.game._race_pending() and
                (manual.is_traced_action(route) or route in ('/api/reset', '/api/plan-submit'))):
            raise TrainingBusy('比赛结果待确认，请先确认当前比赛结果。')
        if route == '/api/train-resolve':
            return training.resolve_locked(self, body, before_cancel=self._require_no_unresolved_evolution_locked)
        if route in ('/api/race-status', '/api/race-cancel'):
            return recovery.race_query_locked(self, route, body)
        if route == '/api/race-accept':
            return recovery.race_action_locked(self, route, body)
        if route in ('/api/plan-status', '/api/plan-cancel'):
            return recovery.plan_query_locked(self, route, body)
        if route == '/api/plan-submit':
            return recovery.submit_plan_locked(self, body)
        if route in ('/api/trace', '/api/trace-export'):
            if body:
                raise ValueError('练习记录查询不接受参数。')
            return dict(game_id=self.game_id, journal=self.journal.export())
        if manual.is_traced_action(route):
            return self._traced_action_locked(route, body)
        if route == '/api/training-episode':
            return training.episode_trace(self.report, body)
        if route == '/api/reset':
            return self._reset_locked(body)
        if route != '/api/state':
            raise ValueError('没有这个操作。')
        return self.state()

    def _reset_locked(self, body):
        if self.progress['status'] == 'running':
            raise TrainingBusy('训练进行中，不能重置练习局。')
        # 先构造成功，再替换旧局；错误输入不破坏当前局。
        source = body.get('race_conflict_source')
        ending = body.get('ending_rule')
        if source is not None and (type(source) is not str or source not in ('gamewith', 'game8')):
            raise ValueError('比赛冲突来源须为gamewith或game8。')
        if ending is not None and (type(ending) is not str or ending not in ('final_evaluation', 'all_evaluations')):
            raise ValueError('结局规则来源无效。')
        seed = body.get('seed')
        if seed is None:
            seed = secrets.randbits(32)
        elif type(seed) is not int or not 0 <= seed <= MAX_SEED:
            raise ValueError('种子须为0到4294967295的整数。')
        unified = self.configuration_version == 3
        preset = body.get('preset_id', self.manual_preset or (UNIFIED_PRESET if unified else 'current-practice'))
        if unified:
            for key, value in UNIFIED_RULES.items():
                if key == 'version':
                    continue
                if key in body and (type(body[key]) is not type(value) or body[key] != value):
                    raise ValueError('统一配置不允许关闭功能或更改固定练习概率。')
        if type(preset) is not str or preset not in self._reset_presets():
            raise ValueError('练习预设无效。')
        from practice_room.policies import training_checkpoint as tc
        explicit = preset != 'current-practice'
        options = {key: body[key] for key in ('laziness_training_enabled', 'laziness_refusal_probability',
                                               'clinic_enabled', 'clinic_success_probability') if key in body}
        if ('laziness_refusal_probability' in options and options.get('laziness_training_enabled') is not True
                or 'clinic_success_probability' in options and options.get('clinic_enabled') is not True):
            raise ValueError('调整概率须明确启用对应练习规则。')
        if self.manual_preset:
            if 'deck' in body:
                if body['deck'] is None:
                    raise ValueError('请选择六张支援卡。')
                if (type(body.get('expected_game_id')) is not str
                        or type(body.get('expected_state_revision')) is not int):
                    raise RequestFieldsError('选卡重开须指定当前局和版本。')
                if (body['expected_game_id'], body['expected_state_revision']) != (self.game_id, self.state_revision):
                    raise TrainingBusy('练习局已变更，请刷新后重新选择。')
                deck = body['deck']
            else:
                if 'expected_game_id' in body or 'expected_state_revision' in body:
                    raise RequestFieldsError('选卡重开请求缺少牌组。')
                deck = deck_selection(self.game._config().values['card_instances'])
            options['content'] = user_island_content(deck)
        candidate = Practice(seed, body.get('affinity', 0),
                             race_conflict_source=source, ending_rule=ending,
                             preset_id=preset if explicit else None,
                             episode_behavior=getattr(self, '_episode_behavior', None), **options)
        # Keep a separate legacy policy when switching profiles, including trained weights.
        legacy_model = (self.model if type(self.model) is TinyPolicy else
                        getattr(self, '_legacy_model', None))
        model = self.model if unified else tc.model_class(candidate.content_identity)(101) if explicit else legacy_model
        if explicit and not self.manual_preset:
            model.validate_practice_content(candidate)
        game_id = secrets.token_urlsafe(18)
        if game_id == self.game_id:
            raise RuntimeError('无法生成不同的练习局标识。')
        journal = PracticeJournal(candidate, game_id=game_id, origin='offline_recording',
                                  max_bytes=PRACTICE_JOURNAL_MAX_BYTES)
        auto_rng = random.Random(candidate.seed + 200000)
        auto_considered = set()
        next_revision = self.state_revision + 1
        response = self.state(game=candidate)
        response['game_id'] = game_id
        response['state_revision'] = next_revision
        validate_response(response)
        if legacy_model is not None:
            self._legacy_model = legacy_model
        self.model = model
        self.game, self.game_id, self.journal, self.auto_rng, self.auto_considered, self.state_revision = (
            candidate, game_id, journal, auto_rng, auto_considered, next_revision)
        return response

    def state(self, report=_CURRENT_REPORT, game=None):
        with self.lock:
            return self._state_locked(report, game)

    def _reset_presets(self):
        # The owning durable adapter fixes V2 archives to the original two presets.
        version = getattr(self, 'configuration_version', 2)
        if type(version) is not int or version not in (1, 2, 3):
            raise ValueError('unsupported practice configuration version')
        if self.manual_preset:
            return (self.manual_preset,)
        if version == 3:
            return (UNIFIED_PRESET,)
        return _RESET_PRESETS[:2] if version == 1 else _RESET_PRESETS

    def _state_locked(self, report=_CURRENT_REPORT, game=None):
        # view 构造训练预览会填充缓存；只在副本上读取，状态请求不改变当前局。
        # Candidate transaction views become durable receipts. Keep DTOs on reads.
        include_display = game is None and report is _CURRENT_REPORT
        candidate = copy.deepcopy(self.game if game is None else game)
        race_simulation = candidate.race_simulation_view(self.game_id)
        # Match the persisted string-key order before quoting: hints also
        # determine alias order and which child first implies a prerequisite.
        # Only the detached view uses this order; policy still sees raw hints.
        candidate.hints = dict(sorted(candidate.hints.items()))
        game = candidate.view()
        if include_display:
            display = event_display(candidate, game.get('event'))
            if display is not None:
                game['event_display'] = display
        clinic_preview = {
            target: dict(available=preview.available, reason=preview.reason,
                         success_probability=preview.success_probability,
                         source='simulated_assumption')
            for target in sorted(CLINIC_LAZY_IDENTITIES)
            for preview in (candidate.clinic_preview(target),)
        }
        fields = vars(candidate)
        if 'clinic_practice' in fields:
            game['clinic_preview'] = clinic_preview
        # Project only the immutable selection and validated per-game rule fields.
        # Missing legacy rule fields mean disabled, as in Practice's own engine.
        config = candidate._config()
        preset_id = config.identity['preset_id'] if config is not None else None
        lazy = fields.get('laziness_training_enabled', False)
        if type(lazy) is not bool:
            raise ValueError('Invalid laziness configuration')
        lazy_probability = fields.get('laziness_refusal_probability') if lazy else None
        if lazy and (type(lazy_probability) not in (int, float)
                     or not math.isfinite(lazy_probability) or not 0 <= lazy_probability <= 1):
            raise ValueError('Invalid laziness probability')
        clinic = candidate._validated_clinic()
        configuration_version = getattr(self, 'configuration_version', 2)
        selected = {
            'preset_id': preset_id,
            'laziness_training_enabled': lazy,
            'laziness_refusal_probability': lazy_probability,
            'clinic_enabled': clinic is not None,
            'clinic_success_probability': clinic['probability'] if clinic is not None else None,
        }
        if configuration_version in (1, 2):
            selected.update(race_conflict_source=candidate.race_conflict_source,
                            ending_rule=candidate.ending_rule)
        configuration = {
            'schema': f'practice-config.v{configuration_version}',
            'capabilities': {
                'reset_presets': list(self._reset_presets()),
                'laziness_training': True,
                'clinic': True,
                'training_with_laziness_or_clinic': configuration_version == 3,
            },
            'selected': selected,
            'clinic_preview': clinic_preview,
        }
        if 7 in game['legal'] and not game['goal'] and not game['ura_stage']:
            game['optional_races'] = [asdict(r) for r in optional_races.races_at(game['turn'], game=candidate)]
        else:
            game['optional_races'] = []
        if report is _CURRENT_REPORT:
            report = self.report
        if isinstance(report, dict):
            traces = report.get('episode_traces')
            report = {k: v for k, v in report.items() if k != 'episode_traces'}
            report['episode_summaries'] = [dict(
                episode=trace.get('episode'), seed=trace.get('seed'),
                policy_seed=trace.get('policy_seed'),
                status=trace.get('status'), model_updates_before=trace.get('model_updates_before'),
                result={k: v for k, v in (trace.get('result') if isinstance(trace.get('result'), dict) else {}).items()
                        if k in ('score', 'fans_estimate', 'fans_complete', 'all_goal_results_passed')
                        and (v is None or type(v) in (int, float, bool, str))}
            ) for trace in traces if isinstance(trace, dict)
            ] if isinstance(traces, list) else []
        response = dict(game=game, configuration=configuration, race_simulation=race_simulation,
                        report=report, game_id=self.game_id, state_revision=self.state_revision,
                        report_job_id=self.report_job_id, training_job_id=self.progress.get('job_id'))
        if self.manual_preset:
            selected['deck'] = deck_selection(config.values['card_instances'])
            configuration['schema'] = 'practice-config.user-island.v1'
            configuration['capabilities']['training_with_laziness_or_clinic'] = False
        if self._network_training_disabled():
            response['network_training_available'] = False
        return response

    def _traced_action_locked(self, route, body):
        return manual.traced_action_locked(self, route, body)

    def _require_no_unresolved_evolution_locked(self):
        if any(r['status'] in ('pending', 'unknown') for r in self.evolution_actions.values()):
            raise TrainingBusy('进化结果未知，操作已暂停。')

    def training_context_locked(self):
        if self.manual_preset:
            raise TrainingBusy('用户牌组仅支持手动练习。')
        self._require_no_unresolved_evolution_locked()
        if self.game._race_pending():
            raise TrainingBusy('比赛结果待确认，请先确认当前比赛结果。')
        # The current trainer only receives seed and affinity; it cannot reproduce
        # these opt-in rules. Fence before any training job is registered.
        if self.configuration_version == 3:
            from practice_room.policies.unified import validate_game
            validate_game(self.game)
            self.model.validate_practice_content(self.game)
            return self.game.seed, self.game.affinity
        if (vars(self.game).get('laziness_training_enabled') is True
                or 'clinic_practice' in vars(self.game)):
            raise TrainingBusy('当前训练不支持已启用的懒散或医疗练习设定，请先重置为默认设定。')
        return self.game.seed, self.game.affinity

    def training_status(self):
        return training.status(self)
