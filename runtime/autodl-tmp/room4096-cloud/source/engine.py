"""独立的离线练习状态机。预览直接只读调用项目纯函数。无游戏接口。"""
import sys
sys.dont_write_bytecode = True  # 连被只读引用的项目模块也不生成 pycache。
import copy
import random
import math
from contextlib import contextmanager
import evolution_facts
from awakening_rules import PRACTICE_ASSUMED_LEVEL, unlocked_awakening_skills
from evolution_rules import RULES, Eligibility, eligible
import events
import extra_events
import race_rules
import ura_rules
import optional_races
from practice_room.content.user_island import USER_PRESET, apply_user_card_effect
from practice_room.races import native_career, optional_g1, tw_career
import race_session
from dataclasses import asdict
from skill_prices import (SKILL_PRICES, INHERITED_SKILL_PRICES, CANONICAL_ALIASES,
                          canonical_skill_name, bwiki_lookup, BWIKI_SHOP_CONNECTED,
                          BWIKI_VERIFIED_PREDECESSORS, BWIKI_ROWS)
from skill_scores import score_skills, unique_skill_score, _G15_IDENTITIES
import itertools
from practice_room import adapters, core, inheritance, scoring, support_cards, training, tw_events, tw_island, tw_kernel
from practice_room.content import ContentBundle
from practice_room.core.runtime import detached, resolve_runtime
from practice_room.core.state_record import RecordFields, project_practice_state
from practice_room.core import displayed, internal
from practice_room.events import dispatch as event_dispatch
from practice_room.events import legacy_dispatch
from practice_room.events import positive_conditions
from practice_room.policies.legacy import StoryTinyPolicy
from practice_room.scoring.attribute_table import attribute_score, load_score_table
from practice_room.skills import binding as skill_binding, catalog as skill_catalog
from practice_room.skills import evolution as skill_evolution, planner as skill_planner
from practice_room.unified_config import (
    CHRISTMAS_FIXED_GATE_BEHAVIORS, CHRISTMAS_FIXED_GATE_TURNS_V3, CHRISTMAS_USER_RULE,
    CHRISTMAS_USER_RULE_BEHAVIORS, OPENING_GUARD_BEHAVIORS, OPTIONAL_G1_TOP3_V4,
)
from data import (ROOT, LABELS, ACTIONS, FACILITIES, INITIAL, GROWTH, CAPS, APTITUDES,
                  OWN_SKILLS, GOALS, PLAN_TURNS, EVAL_TURNS, SPACE, EVAL_STATUS,
                  EVAL_PT, EVAL_BONUS, CARDS, LEGACIES, BASE_PROB, NOTES, TRAINING_HINT_SKILLS)


def load_preview(filename):
    return adapters.load_preview(ROOT, filename)


PREVIEW = load_preview('preview.py')
ISLAND = tw_kernel  # Existing room encoders import the island_training_preview interface here.
SCORE_TABLE = load_score_table()

# 稳定 ID 选用已核对的日文名称，保留来源别名供显示。
SKILL_ALIASES = CANONICAL_ALIASES
def skill_id(name):
    return canonical_skill_name(name)

_strict_plan_equal = skill_planner.strict_plan_equal


def skill_registry():
    return skill_catalog.build_registry(
        SKILL_PRICES, skill_id=skill_id, verified_predecessors=BWIKI_VERIFIED_PREDECESSORS,
        connected=BWIKI_SHOP_CONNECTED)


SKILL_REGISTRY = skill_registry()

# Only these five identities have both a fixed green factor and a sourced price.
# A matching ordinary name alone is never evidence of inheritance.
INHERITED_FIXED = frozenset({'U=ma2', '惠福的船歌', 'Shadow Break',
                             '必须贯彻高贵的使命', '夏日天空下的光晕'})


def inherited_fixed_score(name):
    return scoring.inherited_fixed_score(name, fixed=INHERITED_FIXED, prices=INHERITED_SKILL_PRICES,
                                         lookup=bwiki_lookup, rows=BWIKI_ROWS)


def skill_ancestors(key):
    return skill_catalog.ancestors(key, SKILL_REGISTRY)


def probability(kind, stars, affinity):
    return inheritance.probability(kind, stars, affinity, BASE_PROB)


_UNSET_LAZINESS = object()
_EVENT_RECORD_FIELDS = RecordFields(optional=(
    '_effect_event_history', '_legacy_card_event_history', '_tucker_event_history', 'stat_caps', *tw_island.STATE_FIELDS,
    '_jp_support_turn', '_jp_fired', '_jp_ended',
))
_DEFAULT_LEGACIES = LEGACIES
_DEFAULT_PROBABILITY = probability



class Practice:
    # Immutable selection is shared by candidates, outside per-frame vars(self).
    __slots__ = ('_runtime_config', '__dict__', '__weakref__')

    def __init__(self, seed=1, affinity=0, cards=True, guest_arrival_probability=0.5,
                 race_conflict_source=None, ending_rule=None, *,
                 content: ContentBundle | None = None, preset_id: str | None = None,
                 laziness_training_enabled=_UNSET_LAZINESS, laziness_refusal_probability=_UNSET_LAZINESS,
                 clinic_enabled=_UNSET_LAZINESS, clinic_success_probability=training.CLINIC_PRACTICE_PROBABILITY,
                 episode_behavior: str | None = None):
        # Reinitializing an existing or restored object would destroy its state and
        # could issue the opening reward again. Old objects are never backfilled.
        if self.__dict__:
            raise ValueError('已有状态不能重新初始化；旧局开局奖励状态未知，不自动补发。')
        if type(seed) is not int or type(affinity) is not int or not 0 <= affinity <= 500:
            raise ValueError('种子须为整数。相性须为0到500的整数。')
        # 社区只说第2、4次评价后有时加入3人，概率未知；0.5为可配置练习假设，非官方值。
        # https://wikiwiki.jp/vip_umamusu/無人島へようこそ%20-DESIGN%20YOUR%20ISLAND-
        if (isinstance(guest_arrival_probability, bool) or
                not isinstance(guest_arrival_probability, (int, float)) or
                not math.isfinite(guest_arrival_probability) or not 0 <= guest_arrival_probability <= 1):
            raise ValueError('嘉宾加入练习概率须为0到1的有限数。')
        if race_conflict_source not in (None, 'gamewith', 'game8'):
            raise ValueError('比赛冲突来源须为None、gamewith或game8。')
        if ending_rule not in (None, 'final_evaluation', 'all_evaluations'):
            raise ValueError('结局规则来源无效。')
        lazy_requested, clinic_requested = laziness_training_enabled, clinic_enabled
        if laziness_training_enabled is _UNSET_LAZINESS:
            laziness_training_enabled = False
        if clinic_enabled is _UNSET_LAZINESS:
            clinic_enabled = False
        if type(laziness_training_enabled) is not bool:
            raise ValueError('懒散练习开关须为布尔值。')
        explicit_laziness = laziness_training_enabled or laziness_refusal_probability is not _UNSET_LAZINESS
        if laziness_refusal_probability is _UNSET_LAZINESS:
            laziness_refusal_probability = 0.2
        if (isinstance(laziness_refusal_probability, bool) or
                not isinstance(laziness_refusal_probability, (int, float)) or
                not math.isfinite(laziness_refusal_probability) or
                not 0 <= laziness_refusal_probability <= 1):
            raise ValueError('懒散拒训练习概率须为0到1的有限数。')
        if type(clinic_enabled) is not bool or (clinic_success_probability is not None and
                not training._clinic_probability_valid(clinic_success_probability)):
            raise ValueError("Invalid clinic practice configuration.")
        config = resolve_runtime(content, preset_id, include_cards=bool(cards), episode_behavior=episode_behavior)
        inputs = config.values
        initial = inputs['initial']
        tw_career.calendar()
        native_career.prepare()
        self._runtime_config = config
        self.content_identity = detached(config.identity)
        self.race_conflict_source, self.ending_rule = race_conflict_source, ending_rule
        self.guest_arrival_probability = guest_arrival_probability
        if 'unified_rules' in config.values:
            from practice_room.unified_config import RULES
            # Unified selection always uses the fixed existing practice assumptions.
            if (lazy_requested is False or clinic_requested is False or not cards
                    or laziness_refusal_probability != RULES['laziness_refusal_probability']
                    or clinic_success_probability != RULES['clinic_success_probability']):
                raise ValueError('unified rules cannot be partially configured')
            explicit_laziness = clinic_enabled = True
        if explicit_laziness:
            self.laziness_training_enabled = True
            self.laziness_refusal_probability = laziness_refusal_probability
        if clinic_enabled:
            self.clinic_practice = dict(version=1, probability=clinic_success_probability,
                source="simulated_assumption", history=[])
        self.seed, self.affinity = seed, affinity
        self.rng = random.Random(seed)
        selected_cards = inputs['card_instances'] if cards else ()
        self.cards = [detached(row['effective']) for row in selected_cards]
        if not config.legacy_injections:
            self._explicit_deck_enabled = bool(cards)
            for card, instance in zip(self.cards, selected_cards, strict=True):
                card.update(card_id=instance['card_id'], instance_id=instance['instance_id'])
        self.turn, self.hp, self.max_hp, self.mood = (initial[key] for key in ('turn', 'hp', 'max_hp', 'mood'))
        self.stats = list(inputs['INITIAL'])
        self.stat_caps = list(inputs['CAPS'])
        self.bonds = [c['bond'] for c in self.cards]
        # Ordinary current-snapshot consistency only: public state can be
        # changed and restored, or changed together with this snapshot.
        self._card_bond_binding = {'cards': copy.deepcopy(self.cards), 'bonds': self.bonds.copy(), 'valid': True}
        self.facilities, self.branches, self.counts = [0]*6, [False]*6, [0]*5
        # One opening event, described both generically and for Chrono. This is
        # a community practice assumption, not independently verified TW data.
        self.skill_pt = initial['skill_pt']
        if config.chrono_events and self.skill_pt == 120:
            self.initial_skill_pt_reward = dict(confirmed=True, points=120, status='practice_reference',
                sources=['https://wikiwiki.jp/sppenpen/大将！いつもの！',
                         'https://gamewith.jp/uma-musume/article/show/502422',
                         'https://www.gamekee.com/smn/72212.html'])
        else:
            self.initial_skill_pt_reward = dict(
                confirmed=True, points=self.skill_pt, status='practice_preset', sources=[])
        if cards:
            self.skill_pt += sum(row.get('initial_skill_pt', 0) for row in selected_cards)
        self.pioneer, self.ticket = 0, 0
        self.npc_bond = {'yayoi': 0, 'reporter': 0}
        # New episodes only; this is practice-model provenance, not live data.
        self._reporter_provenance = dict(version=1, complete=True, value=0, changes=[])
        # Independent one-shot state: missing on old saves means unknown.
        self._reporter_ending_once = dict(version=1, state='unprocessed')
        self.npc = {}
        self.bonus_training, self.bonus_pioneer, self.bonus_hint = 0, 0, 0
        self.plan_phase, self.planning, self.plan_space = -1, False, 0
        self.plan, self.selected, self.plan_used = [], set(), 0
        self.built_half, self.built_full = False, False
        self.aptitudes, self.skills, self.hints = dict(inputs['APTITUDES']), list(inputs['OWN_SKILLS']), {}
        self.inherited_hints, self.inherited_learned = {}, set()
        self.inherited_hint_conflicts = set()
        # Explicit offline practice assumption; never an account observation.
        self.awakening_practice = {'status': 'practice_assumption', 'level': inputs['awakening_level']}
        self.done, self.failed, self.passed, self.friend_event = False, False, 0, False
        self.goal_results = [goal.pending() for goal in config.goals]
        # 参与和名次是离线练习记录；奖励、粉丝与实机结果均不由此推断。
        self.race_results = []
        self.chrono_hidden_wins = set()
        self.chrono_hidden_awarded = set()
        self.chrono_watch_awarded = set()
        # JSON-only snapshot: RaceSession locks and dataclasses never enter Practice.
        self.practice_race_session = None
        self.fans_estimate = initial['fans']  # 练习起始粉丝；不是实测人数。
        self.fans_complete = True
        self.evaluation_great = []
        self.evaluation_settled_turns = set()
        self.final_evaluation_delta_settled = False
        self.ending_processed = False
        self.ending_records = []
        self.ura_expired_tickets = None
        self.pending_events, self.conditions = [], set()
        # New episodes only; missing legacy marker remains unknown.
        self.island_choice_state = 'unseen'
        self.practice_character_identity = inputs['character_name']
        # New episodes only. Missing or malformed history on restored objects
        # must never be treated as an empty history.
        self.evolution_history = {'version': 2, 'records': []}
        self.event_outcomes = []
        self.christmas_turn, self.unique_level_delta = None, 0
        self.unique_initial_level = inputs['unique_initial_level']
        self.unique_stars = inputs['stars']
        self.turn_in_progress, self.final_shop = False, False
        self.friend_unlocked, self.outing_stage = False, 0
        self.guest_types, self.guest_positions = [], []
        self.card_event_stages = [0]*5
        self.seen_random_events = set()
        if not config.legacy_injections:
            self._legacy_card_event_history = legacy_dispatch.new_history()
            self._tucker_event_history = legacy_dispatch.new_history()
        if 'effect_events' in inputs:
            self._effect_event_history = event_dispatch.new_history()
        # 仅为练习假设：抓娃娃每局最多入队一次，并非原版频率确认。
        self.crane_game_queued = False
        self._outing_requested = False
        self._last_ordinary_outing = False
        self.boost = [0]*len(self.cards)
        self.positions = [-1]*len(self.cards)
        self.hint_marks = [False]*len(self.cards)
        self.log, self.inheritance_log, self.evaluations = [], [], []
        self._preview_cache = None
        for c in self.cards:
            self.add_stats(c['initial'])
        self.inherit(initial=True)
        self.roll_positions()
        self._pre_action_event_turn = 0
        tw_events.calendar(self, 'opening')
        self._prepare_pre_action_event()

    def _config(self):
        config = getattr(self, '_runtime_config', None)
        if config is None and 'content_identity' in vars(self):
            raise ValueError('当前局缺少所绑定的内容配置；不能按默认内容恢复。')
        return config

    def serialize_state(self) -> dict[str, object]:
        """Project committed fields for immediate journal encoding under its caller's lock."""
        return project_practice_state(self, extensions=(_EVENT_RECORD_FIELDS,))

    def runtime_config_snapshot(self) -> dict | None:
        """Detached full runtime inputs for a journal header; None if unbound."""
        config = self._config()
        if config is None:
            return None
        result = config.episode_snapshot()
        result['active_card_instances'] = self.card_instances
        return result

    @property
    def card_instances(self):
        """Stable IDs in the selected slot order; pre-content episodes have none."""
        config = self._config()
        if config is None:
            return []
        selected = self._require_card_instances()
        if selected is None:
            selected = config.values['card_instances'][:len(self.cards)]
        return [{key: row[key] for key in ('instance_id', 'card_id', 'level')} for row in selected]

    def _require_card_instances(self):
        config = self._config()
        if config is None or config.legacy_injections:
            return None
        enabled = getattr(self, '_explicit_deck_enabled', None)
        if type(enabled) is not bool:
            raise ValueError('card instance binding: explicit slot metadata is missing')
        selected = config.values['card_instances'] if enabled else ()
        support_cards.require_instances(selected, self.cards)
        return selected

    def _runtime_value(self, key, legacy):
        config = self._config()
        if key == 'CAPS' and hasattr(self, 'stat_caps'):
            return self.stat_caps
        return legacy if config is None else config.values[key]

    def _chrono_events_enabled(self):
        config = self._config()
        return config is None or config.chrono_events

    def _legacy_card_events_enabled(self):
        config = self._config()
        if config is None:
            return True
        selected = self._require_card_instances()
        return config.legacy_card_events and (selected is None or bool(selected))

    def _hint_pools(self):
        config = self._config()
        if config is None:
            return TRAINING_HINT_SKILLS
        selected = self._require_card_instances()
        if selected is None:
            return support_cards.legacy_hint_pools(config.values['card_instances'], self.cards)
        return [list(row['hints']) for row in selected]

    def _unique_name(self):
        return self._runtime_value('unique_name', 'Weaving History')

    def _scheduled_goal(self, turn):
        config = self._config()
        return next((goal for goal in config.goals if goal.turn == turn), None) if config else None

    def _goal_keys_by_turn(self):
        config = self._config()
        goals = race_rules.GOALS if config is None else config.goals
        return {goal.turn: goal.key for goal in goals}

    def _race_pending(self):
        state = getattr(self, 'practice_race_session', None)
        return state is not None and state.get('current_race') is not None

    def _require_no_race_pending(self):
        if self._race_pending():
            raise ValueError('请先确认当前双人模拟比赛结果。')

    def _race_session(self, game_id, *, create=False):
        # The server supplies its current Room.game_id while holding Room.lock.
        if type(game_id) is not str or not game_id.strip() or len(game_id) > 256:
            raise ValueError('需要服务端当前局的有效 game_id。')
        state = getattr(self, 'practice_race_session', None)
        if state is None:
            if not create:
                raise ValueError('本局没有双人模拟比赛。')
            session = race_session.RaceSession(game_id, random.Random(f'{self.seed}:practice-race-v1'))
        else:
            session = race_session.RaceSession.from_state(copy.deepcopy(state))
            if session.game_id != game_id:
                raise ValueError('game_id 与本局比赛不匹配。')
        return session

    def race_simulation_view(self, game_id):
        """Detached JSON view; caller holds Room.lock and supplies Room.game_id."""
        state = getattr(self, 'practice_race_session', None)
        if state is None:
            # Validate identity even when there is no session.
            self._race_session(game_id, create=True)
            return dict(session=None, race_id=f'turn:{self.turn}', clocks_remaining=5,
                        note='双人未校准假设，现有角色技能未自动模拟；非真实全场名次或胜率。')
        session = self._race_session(game_id)
        return self._race_public_view(session, session.export_state())

    def _race_public_view(self, session, state):
        public = copy.deepcopy(state)
        # Never send the restorable RNG snapshot to the client.
        del public['rng_state']
        return dict(session=public, race_id=f'turn:{self.turn}',
                    clocks_remaining=session.clocks_remaining, can_retry=session.can_retry,
                    note='双人未校准假设，现有角色技能未自动模拟；非真实全场名次或胜率。')

    def start_race_simulation(self, game_id, race_id, *, player, opponent, distance=None):
        raise ValueError('双人模拟赛事已归档；育成赛请用 step(7)。')

    def retry_race_simulation(self, game_id, race_id, *, expected_attempt_version):
        raise ValueError('历史双人模拟赛事仅供读取。')

    def accept_race_simulation(self, game_id, race_id, *, expected_attempt_version):
        raise ValueError('历史双人模拟结果不能结算育成奖励。')

    @property
    def display_stats(self):
        return [displayed(s) for s in self.stats]

    @property
    def camp(self):
        return core.is_summer_camp(self.turn)

    @property
    def ura_stage(self):
        return {73:'training_preliminary', 74:'preliminary', 75:'training_semifinal',
                76:'semifinal', 77:'training_final', 78:'final'}.get(self.turn)

    @property
    def camp_training(self):
        # 夏季和URA均使用岛合宿训练及合并休息外出规则。
        return self.camp or self.ura_stage is not None

    @property
    def goal(self):
        if self._config() is None:
            return next((g for g in GOALS if g[0] == self.turn), None)
        goal = self._scheduled_goal(self.turn)
        return None if goal is None else goal.legacy_row()

    @property
    def next_goal(self):
        config = self._config()
        if config is None:
            return next((g for g in GOALS if g[0] >= self.turn), None)
        goal = next((goal for goal in config.goals if goal.turn >= self.turn), None)
        return None if goal is None else goal.legacy_row()

    @property
    def next_goal_requirement(self) -> dict | None:
        """Resolved policy observation fields; None max_rank means participation."""
        config = self._config()
        if config is None:
            row = self.next_goal
            rule = next((g for g in race_rules.GOALS if row and g.turn == row[0]), None)
            return None if rule is None else dict(
                goal_id=rule.key, rule_key=rule.key, turn=rule.turn, distance_m=rule.distance, max_rank=rule.max_rank)
        goal = next((goal for goal in config.goals if goal.turn >= self.turn), None)
        return None if goal is None else dict(
            goal_id=goal.goal_id, rule_key=goal.rule_key, turn=goal.turn,
            distance_m=goal.distance, max_rank=goal.max_rank)

    @property
    def all_goal_results_passed(self):
        """All scheduled targets passed; not URA or live completion."""
        return all(result['status'] == 'passed' for result in self.goal_results)

    def _record_goal_result(self, turn, rank=None, rank_source=None):
        # The manual API still registers this method's error code for old clients.
        raise ValueError('目标名次由本场原生比赛结算。')

    def add_stats(self, gains):
        self._require_no_race_pending()
        caps = self._runtime_value('CAPS', CAPS)
        for i, n in enumerate(gains[:5]):
            self.stats[i] = core.apply_stat_gain(self.stats[i], n, caps[i])
        self._preview_cache = None

    def hp_add(self, n):
        self._require_no_race_pending()
        self.hp = max(0, min(self.max_hp, self.hp + n))

    def add_hint(self,name,level, *, inherited_factor=False):
        self._require_no_race_pending()
        if type(name) is int:
            from skill_prices import tw_skill_key
            name = tw_skill_key(name)
        key = skill_id(name)
        # Old states have no provenance. Existing same-name hints remain ambiguous.
        inherited = getattr(self, 'inherited_hints', {})
        conflicts = getattr(self, 'inherited_hint_conflicts', set())
        factor = inherited_factor and name in INHERITED_FIXED and name in INHERITED_SKILL_PRICES
        if factor:
            if key in self.hints and key not in inherited:
                conflicts.add(key)
            inherited[key] = min(5, inherited.get(key, 0) + level)
        elif key in inherited:
            conflicts.add(key)
        self.inherited_hints, self.inherited_hint_conflicts = inherited, conflicts
        old = max((v for k,v in self.hints.items() if skill_id(k)==key),default=0)
        for alias in [k for k in self.hints if skill_id(k)==key]:
            del self.hints[alias]
        self.hints[key] = min(5,old+level)

    def inherit(self, initial=False):
        self._require_no_race_pending()
        from data import NON_SKILL_FACTORS
        config = self._config()
        behavior = inheritance.bound_behavior(config, vars(self).get('content_identity'))
        legacies = self._runtime_value('LEGACIES', LEGACIES)
        non_skill = self._runtime_value('NON_SKILL_FACTORS', NON_SKILL_FACTORS)
        if config is None or (config.legacy_injections and probability is not _DEFAULT_PROBABILITY):
            chance = probability
        else:
            base = config.values['BASE_PROB']
            def chance(kind, stars, affinity):
                return inheritance.probability(kind, stars, affinity, base)
        # Keep the legacy offline test injection for implicit default episodes.
        if config is not None and config.legacy_injections and LEGACIES is not _DEFAULT_LEGACIES:
            legacies = LEGACIES
        activated = []
        # The legacy opening table caps gains at A. Retain an explicitly
        # configured S instead of asking the A-capped table to index it.
        grades = self.aptitudes
        if initial and 'S' in grades.values():
            grades = {name: 'A' if grade == 'S' else grade for name, grade in grades.items()}
        for effect in inheritance.effects(
                legacies, LABELS, grades, non_skill, initial=initial,
                rng=self.rng, affinity=self.affinity, chance=chance, behavior=behavior, learned_skills=self.skills):
            if isinstance(effect, inheritance.StatGain):
                self.add_stats(effect.gains)
            elif isinstance(effect, inheritance.CapGain):
                self.stat_caps = [cap + n for cap, n in zip(self.stat_caps, effect.gains, strict=True)]
            elif isinstance(effect, inheritance.AptitudeChange):
                if not initial or self.aptitudes[effect.name] != 'S':
                    self.aptitudes[effect.name] = effect.grade
            elif isinstance(effect, inheritance.HintGain):
                self.add_hint(effect.name, effect.level, inherited_factor=effect.inherited_factor)
            note = effect if isinstance(effect, str) else effect.note
            if note is not None:
                activated.append(note)
        text = ('开局继承' if initial else f'第{self.turn}回合4月继承（近似）')
        self.inheritance_log.append(dict(title=text, activated=activated))
        self.log.append(text)

    def specialty_up(self, card_type):
        if card_type not in range(5):
            return 0
        rows = tw_kernel.rules().board(self)[card_type]
        period = 3 if self.ura_stage else 2 if self.camp else 0
        return tw_kernel.sum_effect(rows, 201, (9, period), tw_kernel.COMMANDS[card_type])

    def position_up(self):
        return tw_kernel.sum_effect(tw_kernel.rules().board(self)[5], 205, (9,))

    def pick_position(self, probs, head, friend_here, friend_like):
        self._require_no_race_pending()
        total = sum(probs)
        while True:
            roll = self.rng.randrange(total)
            acc = 0
            at = 5
            for i, weight in enumerate(probs):
                acc += weight
                if roll < acc:
                    at = i
                    break
            if at < 5 and (head[at] >= 5 or (friend_like and friend_here[at])):
                continue
            return at

    def roll_positions(self):
        self._require_no_race_pending()
        self._require_card_instances()
        # Game.cpp randomDistributeHeads。第六项是不出现，不是海之家。
        # 随机数用 Python，不保证和 C++ 同一颗种子走出同一序列。
        self._preview_cache = None
        head, friend_here = [0]*5, [False]*5
        positions = [-1]*len(self.cards)
        source_turn = self.turn - 1
        up = self.position_up()
        placement = tw_kernel.rules().config['placement']
        weight = placement['facility_weight']
        self.npc = {}
        if not self.camp_training:
            for name in ("yayoi", "reporter"):
                if name == "reporter" and source_turn < 12:
                    continue
                at = self.pick_position([100,100,100,100,100,200], head, friend_here, True)
                self.npc[name] = at
                if at < 5:
                    head[at] += 1
                    friend_here[at] = True
        order = [i for i,c in enumerate(self.cards) if c["type"] != 5]
        self.rng.shuffle(order)
        absent = placement['away_weight'] * (100 - up) // 100
        for i in order:
            c = self.cards[i]
            main = weight + c["specialty"] + self.specialty_up(c["type"]) + self.boost[i]
            probs = [weight]*5 + [absent]
            probs[c["type"]] = main
            at = self.pick_position(probs, head, friend_here, False)
            positions[i] = at if at < 5 else -1
            if at < 5:
                head[at] += 1
        self.guest_positions = []
        for _ in self.guest_types:
            at = self.pick_position([100,100,100,100,100,absent], head, friend_here, False)
            self.guest_positions.append(at if at < 5 else -1)
            if at < 5:
                head[at] += 1
        for i,c in enumerate(self.cards):
            if c["type"] != 5:
                continue
            if source_turn < 2:
                positions[i] = -1
                continue
            at = self.pick_position([100,100,100,100,100,100-up], head, friend_here, True)
            positions[i] = at if at < 5 else -1
            if at < 5:
                head[at] += 1
                friend_here[at] = True
        self.positions = positions
        self.boost = [0]*len(self.cards)
        self.hint_marks = tw_kernel.hint_marks(self)

    def shiny(self, i):
        return self.bonds[i] >= 80 and 0 <= self.positions[i] < 5 and (
            self.cards[i]['type'] == self.positions[i])

    def effect(self, i, *, island=False):
        return tw_kernel.card_effect(self, self._require_card_instances(), i, island)

    def _invalidate_skill_training_preview(self):
        self._preview_cache = None

    def request(self):
        instances = self._require_card_instances()
        return adapters.ordinary_request(
            turn=self.turn, stats=self.stats, caps=self._runtime_value('CAPS', CAPS),
            growth=list(self._runtime_value('GROWTH', GROWTH)), counts=self.counts,
            hp=self.hp, max_hp=self.max_hp, mood=self.mood, facilities=self.facilities,
            branches=self.branches, bonus_training=self.bonus_training, bonus_pioneer=self.bonus_pioneer,
            cards=self.cards, positions=self.positions, bonds=self.bonds, guest_positions=self.guest_positions,
            condition_ids={self._condition_identity(x) for x in self.conditions},
            shiny=self.shiny, effect=lambda i: tw_kernel.card_effect(self, instances, i, False))

    def _island_request_and_rng(self):
        # 只在副本上抽签；实际执行成功时才提交副本的 RNG 状态。
        preview_rng = random.Random()
        preview_rng.setstate(self.rng.getstate())
        request = tw_kernel.ticket_request(self, preview_rng)
        return request, preview_rng.getstate()

    def island_request(self):
        return self._island_request_and_rng()[0]

    def _training_condition_preview(self, model, value_key):
        enabled = vars(self).get('laziness_training_enabled', False)
        if type(enabled) is not bool:
            raise ValueError('懒散练习身份无效，不能结算。')
        return training.condition_preview(model, value_key,
            ({self._condition_identity(x) for x in self.conditions} if enabled else self.conditions),
            getattr(self, 'laziness_refusal_probability', None), enabled=enabled)

    def previews(self, *, cache=True):
        self._require_card_instances()
        # Keep legacy memoization for direct callers and action settlement.
        # Read-only callers can calculate without changing the recorded cache.
        if self.pending_events:
            return []
        models = self._preview_cache
        if models is None:
            models = tw_kernel.ordinary(self)
            if cache:
                self._preview_cache = models
        return [self._training_condition_preview(p, 'trainValue') for p in models]

    def island_preview(self):
        if self.pending_events:
            return None
        if len(self.cards) != 6 or not self.ticket or self.camp or self.ura_stage or self.goal or self.done:
            return None
        model = tw_kernel.ticket_preview(self.island_request())
        return self._training_condition_preview(model, 'mj_islandValue')

    def legal_actions(self):
        self._require_card_instances()
        if self._race_pending() or self.done or self.final_shop or self.turn_in_progress or self.planning or self.pending_events:
            return []
        if self.goal or self.turn in (74,76,78):
            return [7]
        if self.ura_stage:
            return list(range(5)) + [6]
        actions = list(range(5)) + ([6] if self.camp else [5,6])
        # 夏季合宿可参加目标外赛事；URA训练回合另行限制。
        from practice_room.races.tw_career import optional_program_ids
        if 13 <= self.turn <= 72 and optional_program_ids(self):
            actions.append(7)
        if self.ticket and not self.camp and len(self.cards)==6:
            actions.append(8)
        return actions

    def facility_choices(self):
        return tw_island.facility_choices(self, FACILITIES)

    def choose_facility(self, typ, branch=False):
        self._require_no_race_pending()
        if self.pending_events:
            raise ValueError('请先处理事件。')
        c = next((c for c in self.facility_choices() if c['type']==typ and c['branch'] is branch),None)
        if c is None:
            raise ValueError('不能这样建设。请点当前可选设施。')
        self.plan.append(c)
        self.selected.add(typ)
        self.plan_used += c['cost']

    def finish_plan(self):
        tw_island.finish_plan(self)

    def recommend(self):
        self._require_no_race_pending()
        if self.pending_events:
            raise ValueError('请先处理事件。')
        if not self.planning:
            raise ValueError('现在不是建设回合。')
        # 第一次先速耐本能路线；第二次海之家优先。每期每类最多一次。
        order = [0,1,2,3,4,5] if self.plan_phase==0 else [5,0,1,4,2,3] if self.plan_phase==1 else [0,1,2,3,4,5]
        for typ in order:
            c = next((x for x in self.facility_choices() if x['type']==typ and not x['branch']),None)
            if c:
                self.choose_facility(typ, False)
        self.finish_plan()

    def build(self, full):
        tw_island.build(self, full)

    def add_pioneer(self, n):
        tw_island.add_pioneer(self, n)

    def camp_build(self):
        tw_island.camp_build(self)

    def _participants(self, ids, island=False):
        if legacy_dispatch.uses_instances(self):
            status, slot = self._tucker_card_status()
            friend = slot if status is True and slot in ids else None
        else:
            friend = (next((i for i in ids if self.cards[i]['type']==5), None)
                      if self._legacy_card_events_enabled() else None)
        bond = tw_kernel.rules().config['bond']
        for i in ids:
            gain = bond['training_gain'] if not island else bond[
                'ticket_other' if self.cards[i]['type'] == 5 else 'ticket_normal']
            self._set_bond(i, min(bond['max'], self.bonds[i] + gain))
            if friend is not None and i != friend:
                self.boost[i] = tw_kernel.shared_specialty(self, friend)
        return friend

    def _skill_binding(self):
        return skill_binding.bind(
            self._config(), getattr(self, 'practice_character_identity', None),
            island_evaluation_turns=EVAL_TURNS)

    def _evolution_snapshot(self):
        """Caller serializes mutations; capture one detached Practice snapshot."""
        snapshot = copy.deepcopy(self)
        binding = snapshot._skill_binding()
        state = vars(snapshot)
        captured = evolution_facts.capture_bound(state, binding)
        # RNG is encoded by its state. The preview cache and callable instance
        # overrides of class methods are not persisted gameplay fields.
        revision_fields = {key: value for key, value in state.items()
                           if key not in ('rng', '_preview_cache')
                           and not (callable(value) and callable(getattr(Practice, key, None)))}
        revision = skill_evolution.snapshot_revision(
            revision_fields, snapshot.rng.getstate(), binding, captured)
        return snapshot, captured, revision

    @staticmethod
    def _evolution_identity(game, rule):
        return skill_evolution.original_identity(
            getattr(game, 'skills', None), rule, index=evolution_facts._index(),
            bwiki_rows=BWIKI_ROWS)

    def evolution_view(self):
        game, captured, revision = self._evolution_snapshot()
        index = evolution_facts._index()
        return skill_evolution.view(
            vars(game), captured, revision, race_pending=game._race_pending(),
            binding=game._skill_binding(), rules=RULES, eligible=eligible, index=index,
            bwiki_rows=BWIKI_ROWS, distance_counts=evolution_facts.distance_practice_counts(
                getattr(game, 'skills', None), index))

    def evolve_skill(self, target_id, revision):
        """One explicit choice; stale snapshots and unknown states fail closed."""
        if type(target_id) is not str or target_id not in RULES or type(revision) is not str:
            raise ValueError('无效的进化目标或版本。')
        if target_id not in self._skill_binding().evolution_ids:
            raise ValueError('当前内容未绑定此进化规则。')
        first_game, first_capture, first_revision = self._evolution_snapshot()
        first_result = eligible(target_id, first_capture.facts)
        view = self.evolution_view()
        if revision != view['revision']:
            raise ValueError('状态已变化，请重新查看进化候选。')
        second_game, second_capture, second_revision = self._evolution_snapshot()
        second_result = eligible(target_id, second_capture.facts)
        if (revision != first_revision or revision != second_revision or
                first_capture.facts != second_capture.facts or
                first_result is not Eligibility.ELIGIBLE or second_result is not Eligibility.ELIGIBLE):
            raise ValueError('进化事实或资格已变化。')
        row = next((r for r in view['candidates'] if r['target_id'] == target_id), None)
        if row is None:
            raise ValueError('当前内容未绑定此进化规则。')
        if not row['selectable']:
            raise ValueError('当前不能进化：' + row['eligibility'])
        rule = RULES[target_id]
        identity = self._evolution_identity(second_game, rule)
        if identity is None or identity != self._evolution_identity(first_game, rule) or identity != self._evolution_identity(self, rule):
            raise ValueError('技能身份不明确。')
        original, target = identity
        skills = self.skills.copy()
        skills[skills.index(original)] = target
        history = copy.deepcopy(self.evolution_history)
        history['records'].append(dict(kind=rule.kind, original_id=rule.original_id,
                                       target_id=target_id, original_name=original, target_name=target))
        log = self.log + [f'进化 {original} → {target}（社区练习假设；未扣技能点）。']
        old = self.skills, self.evolution_history, self.log
        try:
            self.skills, self.evolution_history, self.log = skills, history, log
            new_revision = self._evolution_snapshot()[2]
            if (type(new_revision) is not str or len(new_revision) != 64 or new_revision == revision
                    or any(c not in '0123456789abcdef' for c in new_revision)):
                raise ValueError('进化后状态版本无法确认，已取消结算。')
        except BaseException:
            self.skills, self.evolution_history, self.log = old
            raise
        self._invalidate_skill_training_preview()
        return dict(status='evolved', target_id=target_id, original_id=rule.original_id,
                    kind=rule.kind, revision=new_revision)

    def awakening_practice_view(self):
        return skill_binding.awakening_view(
            self._skill_binding(), getattr(self, 'practice_character_identity', None),
            getattr(self, 'awakening_practice', None), skill_id=skill_id,
            unlock=unlocked_awakening_skills)

    def skill_shop(self):
        from skill_prices import tw_skill_key
        config = self._config()
        unlocked = list(self.awakening_practice_view()['unlocked'])
        if config is not None:
            unlocked.extend({'name': tw_skill_key(sid)} for sid in config.values.get('starting_skill_ids', ()))
        return skill_catalog.quote_shop(
            hints=self.hints, skills=self.skills, conditions=self.conditions,
            unlocked=unlocked,
            history=getattr(self, 'evolution_history', None),
            inherited_hints=getattr(self, 'inherited_hints', {}),
            inherited_learned=getattr(self, 'inherited_learned', set()),
            conflicts=getattr(self, 'inherited_hint_conflicts', set()),
            registry=SKILL_REGISTRY, inherited_fixed=INHERITED_FIXED, inherited_prices=INHERITED_SKILL_PRICES,
            skill_id=skill_id, skill_ancestors=skill_ancestors,
            evolution_index=evolution_facts._index(), evolution_rules=RULES)

    def buy_skill(self, name):
        self._require_no_race_pending()
        key = str(name) if type(name) is int else skill_id(name) if isinstance(name, str) else None
        entry = skill_catalog.purchase_quote(
            self.skill_shop(), key, points=self.skill_pt, done=self.done,
            pending_events=bool(self.pending_events), turn_in_progress=self.turn_in_progress)
        self.skill_pt -= entry['cost']
        key = str(entry['skill_id'])
        self.skills.append(key)
        if entry.get('inherited_factor'):
            self.inherited_learned = getattr(self, 'inherited_learned', set()) | {key}
        self.log.append(f"学习{key}：消耗{entry['cost']}技能点（取整近似）。")
        self._invalidate_skill_training_preview()

    def _skill_plan_increment(self, name):
        return skill_planner.score_increment(
            name, skills=self.skills, aptitudes=self.aptitudes, score_skills=score_skills,
            unique_name=self._unique_name(),
            inherited_hints=getattr(self, 'inherited_hints', {}),
            inherited_learned=getattr(self, 'inherited_learned', set()))

    def _skill_score_loss_risks(self, name):
        return skill_planner.score_loss_risks(
            name, skills=self.skills, aptitudes=self.aptitudes, score_skills=score_skills,
            unique_name=self._unique_name(),
            inherited_learned=getattr(self, 'inherited_learned', set()),
            skill_ancestors=skill_ancestors)

    def plan_skill_spend(self, mode='conservative'):
        """Preview on a detached game; execution still requires an explicit valid plan."""
        return skill_planner.plan_skill_spend(
            copy.deepcopy(self), mode, race_pending=self._race_pending(),
            score_skills=score_skills, skill_ancestors=skill_ancestors)

    def execute_skill_spend(self, plan):
        """Explicit offline batch purchase, atomically rolled back on failure."""
        self._require_no_race_pending()
        if (type(plan) is not dict or type(plan.get('mode')) is not str or
                plan['mode'] not in ('conservative', 'spend_max')):
            raise ValueError('购买方案已变化或无效，请重新估算。')
        try:
            matches = _strict_plan_equal(plan, self.plan_skill_spend(mode=plan['mode']))
        except RecursionError:
            matches = False
        if not matches:
            raise ValueError('购买方案已变化或无效，请重新估算。')
        if plan['blocked'] or not plan['steps']:
            raise ValueError('当前没有可执行的购买方案。')
        state = copy.deepcopy(self.__dict__)
        rng = self.rng
        skills_ref, log_ref = self.skills, self.log
        inherited_ref = getattr(self, 'inherited_learned', None)
        try:
            for step in plan['steps']:
                row = next((r for r in self.skill_shop() if r['name'] == step['name']), None)
                if not row or row['cost'] != step['cost']:
                    raise ValueError('购买价格已变化，请重新估算。')
                self.buy_skill(step['name'])
            if self.skill_pt != plan['points_after']:
                raise ValueError('购买结果与方案不符。')
        except BaseException:
            # Preserve references held by a caller as well as the Practice state.
            skills_ref[:] = state['skills']
            log_ref[:] = state['log']
            if inherited_ref is not None:
                inherited_ref.clear()
                inherited_ref.update(state['inherited_learned'])
            self.__dict__.clear()
            self.__dict__.update(state)
            self.skills, self.log = skills_ref, log_ref
            if inherited_ref is not None:
                self.inherited_learned = inherited_ref
            rng.setstate(state['rng'].getstate())
            self.rng = rng
            raise
        return dict(purchased=copy.deepcopy(plan['steps']), points_before=plan['points_before'],
                    points_after=self.skill_pt, mode=plan['mode'],
                    score_warnings=copy.deepcopy(plan['score_warnings']))

    def finish_episode(self):
        self._require_no_race_pending()
        if not self.final_shop or self.done or self.pending_events or self.turn_in_progress:
            raise ValueError('现在不能结束练习。')
        self.final_shop = False
        self.done = True
        self.log.append('练习房结算完成；比赛和粉丝为练习假设或估计，未知项保留。')

    def _classified_pending(self):
        if not self.pending_events:
            raise ValueError('没有待处理事件。')
        item = self.pending_events[0]
        if item.get('kind') == 'training_injury' and 'classification' not in item:
            return tw_kernel.injury(item['trained'], item['worst'])
        if item.get('kind') in ('training_injury', 'jp_extra_training', 'jp_acupuncture'):
            return copy.deepcopy(item)
        current = tw_events.head(self)
        if current is not None:
            return current
        authored = event_dispatch.verified_head(self)
        if authored is not None:
            return authored
        tucker = legacy_dispatch.verified_tucker_head(self)
        if tucker is not None:
            return tucker
        bound = legacy_dispatch.verified_head(self)
        if bound is not None:
            return bound
        self.pending_events[0] = self._classify_practice_event(self.pending_events[0])
        return self.pending_events[0]

    def _binding_valid(self):
        """Compare current snapshots; this is not tamper or history proof."""
        binding = getattr(self, '_card_bond_binding', None)
        cards, bonds = getattr(self, 'cards', None), getattr(self, 'bonds', None)
        if type(binding) is not dict or binding.get('valid') is not True:
            return False
        if type(cards) is not list or type(bonds) is not list or len(cards) != len(bonds):
            return False
        if any(type(x) is not int or not 0 <= x <= 100 for x in bonds):
            return False
        if any(type(c) is not dict or any(type(c.get(k)) is not str or not c[k]
                for k in ('name', 'title', 'rarity')) or type(c.get('type')) is not int for c in cards):
            return False
        selected = self._require_card_instances()
        identities = ([row['instance_id'] for row in selected] if selected is not None else
                      [(c['name'], c['title'], c['rarity'], c['type']) for c in cards])
        return (len(set(identities)) == len(cards) and
                binding.get('cards') == cards and binding.get('bonds') == bonds)

    def _set_bond(self, slot, value):
        # Unexplained public-list edits invalidate the binding; never rebind.
        valid = self._binding_valid()
        binding = getattr(self, '_card_bond_binding', None)
        if type(binding) is dict and not valid:
            binding['valid'] = False
        self.bonds[slot] = value
        if valid:
            binding['bonds'][slot] = value

    @staticmethod
    def _is_tucker_normal(item):
        if item.get('random_event_id') != 28:
            return False
        reference = (extra_events.CARD_NORMAL + extra_events.CHARACTER_EVENTS)[28]
        allowed = set(reference) | {'random_event_id', '_classified', 'classification', 'automatic', 'pre_action_turn'}
        note = reference.get('note', '')
        if 'pre_action_turn' in item:
            if type(item['pre_action_turn']) is not int or not 1 <= item['pre_action_turn'] <= 72:
                return False
            note += (' 行动前发生为日服社区参考；40%和池内等权为练习假设，'
                     '固定事件及合宿例外不完整，无人岛台服适用未知。')
        return (set(item) <= allowed and item.get('note') == note and
                all(item.get(key) == value for key, value in reference.items() if key != 'note'))

    def _tucker_card_status(self):
        """Return True, False, or None and the matching slot for the fixed SSR."""
        for i, row in enumerate(self._require_card_instances() or ()):
            if row['support_card_id'] == 30257:
                return True, i
        return False, None

    def _tucker_actions_enabled(self):
        return self._tucker_card_status()[0]

    def _queue_tucker_event(self, kind, *, stage=None, slot=None, front=False):
        return tw_events.queue_tucker(self, kind, stage=stage, front=front)

    def _queue_tucker_classic_new_year(self):
        if not legacy_dispatch.uses_instances(self) and not self._legacy_card_events_enabled():
            return
        item = events.tucker_classic_new_year_reference()
        if (any(r.get('kind') == 'tucker_classic_new_year' or r.get('event') == item['title']
                for r in self.event_outcomes) or
                any(e.get('kind') == 'tucker_classic_new_year' or e.get('title') == item['title']
                    for e in self.pending_events) or
                any(line.startswith(f"事件 {item['title']}：") for line in self.log)):
            return
        card, slot = self._tucker_card_status()
        unlocked = getattr(self, 'friend_unlocked', None)
        if card is False or unlocked is False:
            return
        if card is not True or unlocked is not True:
            self.event_outcomes.append(dict(event=item['title'], kind='tucker_classic_new_year',
                status='unknown', selected=None, selected_by='automatic', probability=None,
                source=item['source'], candidates=copy.deepcopy(item['choices']), applied_effect={},
                reason='塔可卡身份、满凸加成或进入第25回合前的外出开放状态不足。'))
            return
        self._queue_tucker_event('new_year', slot=slot)

    def _island_choice_presence(self, index):
        # Exact identities only; unknown names never establish absence.
        aliases = (
            {'艾尼风神', '艾尼風神', 'アイネスフウジン'},
            {'黄金城市', '黃金城市', 'ゴールドシチー'},
            {'目白莱恩', '目白雷恩', 'メジロライアン'},
            {'樱花千代王', '櫻花千代王', 'サクラチヨノオー'},
            {'玉藻十字', 'タマモクロス'},
            {'塔可拜茵', 'タッカーブライン'},
        )
        known = set().union(*aliases, {'时代创世', '時代創世', 'クロノジェネシス'})
        identity = getattr(self, 'practice_character_identity', None)
        char = (True if identity in aliases[index] else False if identity in known else None) if type(identity) is str else None
        config = self._config()
        if config is not None and not config.legacy_injections and not config.chrono_events:
            char = None
        # Card identity requires a matching name/title/rarity/type tuple. A slot,
        # partial title or an arbitrary name cannot bind one card to another.
        # Additional cards remain unknown until their tuple is sourced.
        # https://umamusume.gorillawiki.jp/entry/supportcard
        # https://uma.gamertb.com/support/3-黃金城市
        # https://uma.gamertb.com/support/55-目白雷恩
        # https://gamewith.jp/uma-musume/article/show/277329
        # https://uma.gamertb.com/support/12-玉藻十字
        verified = [
            ('アイネスフウジン', '飛び出せ、キラメケ', 'SSR', 3, 0),
            ('黃金城市', 'Run(my)way', 'SSR', 0, 1),
            ('目白雷恩', '努力鍛鍊！回應聲援！', 'SR', 2, 2),
            ('サクラチヨノオー', '今ぞ盛りのさくら花', 'SSR', 1, 3),
            ('玉藻十字', '劈開天際的閃電娘！', 'SSR', 1, 4),
            (CARDS[5]['name'], CARDS[5]['title'], CARDS[5]['rarity'], CARDS[5]['type'], 5),
        ]
        baseline = {(c['name'], c['title'], c['rarity'], c['type']) for c in CARDS}
        mapping = {(name, title, rarity, typ): i for name, title, rarity, typ, i in verified}
        cards = getattr(self, 'cards', None)
        if config is not None and config.identity['preset_id'] == USER_PRESET:
            owners = ('ines-fujin', 'gold-city', 'mejiro-ryan', 'sakura-chiyono-o',
                      'tamamo-cross', 'tucker-bryne')
            card = None if not self._binding_valid() else any(
                row['character_id'] == owners[index] for row in self._require_card_instances())
        elif not self._legacy_card_events_enabled() or not self._binding_valid() or type(cards) is not list:
            card = None
        else:
            keys = [(c['name'], c['title'], c['rarity'], c['type']) for c in cards]
            if any(mapping.get(key) == index for key in keys):
                card = True
            elif all(key in baseline or key in mapping for key in keys):
                card = False
            else:
                card = None
        if char is True or card is True:
            return True
        if char is False and card is False:
            return False
        return None

    def _queue_island_choice(self):
        if self.turn != 65 or getattr(self, 'island_choice_state', None) != 'unseen':
            return
        if any(e.get('kind') == 'island_choice' or e.get('title') == 'トレセン島のススメ' for e in self.pending_events):
            return
        if any(e.get('kind') == 'island_choice' or e.get('event') == 'トレセン島のススメ' for e in self.event_outcomes):
            return
        self.pending_events.append(events.island_choice())
        self.island_choice_state = 'queued'
        self.log.append('事件入队 トレセン島のススメ：' + events.ISLAND_CHOICE_NOTE)
        return True

    def _resolve_island_choice(self, current, index, selected_by):
        reference = events.classify_event(events.island_choice())
        if not _strict_plan_equal(current, reference):
            raise ValueError('无人岛选项事件结构无法核验，保持待处理。')
        state = getattr(self, 'island_choice_state', None)
        if state == 'settled':
            self.pending_events.pop(0)
            self.log.append('事件 トレセン島のススメ：重复待处理项，未重复发放。')
        elif state != 'queued' or self.turn != 65 or self.turn_in_progress:
            raise ValueError('事件状态或日期未知，保持待处理，禁止补发。')
        else:
            present = self._island_choice_presence(index)
            name, jp, gold, white = events.ISLAND_CHOICE_ROWS[index]
            hint = gold if present is True else white if present is False else None
            if hint is not None:
                self.add_hint(hint, 1)
            self.pending_events.pop(0)
            self.island_choice_state = 'settled'
            self.event_outcomes.append(dict(event=current['title'], kind='island_choice',
                turn=self.turn, selected=name, selected_by=selected_by,
                status='practice_reference' if hint else 'unknown', presence=present,
                applied_effect={'hint': [hint, 1]} if hint else {},
                source=current['source'], note=current['note']))
            self.log.append(f"事件 {current['title']}：{name}，" +
                (f'{hint}提示Lv+1' if hint else '身份未知，提示unknown未发放') + '；' + current['note'])
        if not self.pending_events and not self.done and not self.final_shop:
            self.roll_positions()

    def _classify_practice_event(self, item):
        # The old direct extra_event path omitted the ID; require the complete
        # original pool record, not a title or a custom support-event label.
        if 'random_event_id' not in item:
            reference = (extra_events.CARD_NORMAL + extra_events.CHARACTER_EVENTS)[28]
            allowed = set(reference) | {'_classified', 'classification', 'automatic'}
            if set(item) <= allowed and all(item.get(key) == value for key, value in reference.items()):
                item = copy.deepcopy(item)
                item['random_event_id'] = 28
        item = events.classify_event(item)
        # Older saved events may already be classified as player choices.
        if (item.get('kind') == 'scenario_ending_conflict' or item.get('title') in (
                '圣诞事件时间存在来源冲突', '情人节：粉丝条件是否满足？',
                '粉丝感谢祭：条件是否满足？', '圣诞：粉丝条件是否满足？')):
            item.update(automatic=True, classification='automatic')
        history_title = '『徒然、歴史語り』~偉大な先達編~'
        reference = next((r for r in extra_events.chrono_random_references()
                          if r['title'] == history_title), None)
        choices = item.get('choices', [])
        if (reference and item.get('title') == history_title and
                item.get('category') == '角色随机事件' and len(choices) == 1
                and choices[0].get('label') == '选择なし'):
            item.update(automatic=True, classification='automatic')
            turn = (item.get('occurrence_turn') if 'occurrence_turn' in item else
                    self.turn if self.turn_in_progress else None)
            valid = type(turn) is int and 1 <= turn <= 72
            variants = reference['variants']
            choice = 0 if valid and (turn - 1) % 24 < 12 else 1
            choices[0]['effect'] = copy.deepcopy(variants[choice]['effect']) if valid else {}
            item['seasonal_reference'] = dict(turn=turn if valid else None,
                status='reference_estimate' if valid else 'unknown',
                candidates=copy.deepcopy(variants), source=reference['source'])
            if reference['source'] not in item['source']:
                item['source'] += ' | ' + reference['source']
            item['note'] = ('按练习日历发生回合选择上下半年候选；旧事件日期不足时保留unknown。'
                            '日服社区参考，无人岛台服未实测。')
        return item

    def _event_view(self):
        if not self.pending_events:
            return None
        item = self.pending_events[0]
        if item.get('kind') == 'training_injury' and 'classification' not in item:
            return tw_kernel.injury(item['trained'], item['worst'])
        if item.get('kind') in ('training_injury', 'jp_extra_training', 'jp_acupuncture'):
            view = copy.deepcopy(item)
            if item['kind'] == 'jp_acupuncture':
                view['choices'] = tw_kernel.acupuncture_choices()
            return view
        current = tw_events.head(self)
        if current is not None:
            return current
        authored = event_dispatch.verified_head(self)
        if authored is not None:
            return authored
        item = (legacy_dispatch.verified_tucker_head(self) or legacy_dispatch.verified_head(self)
                or self._classify_practice_event(self.pending_events[0]))
        if self._positive_condition_practice_enabled():
            item = events.current_positive_condition_effects(item)
        # Preview only the single, fully specified direct effect.  This is a
        # pre-settlement field copy, not a prediction of capped state changes.
        if self._is_tucker_normal(item) or item.get('legacy_tucker_candidate', {}).get('kind') == 'guidance':
            card, _ = self._tucker_card_status()
            if not (self._binding_valid() and card is True):
                item['note'] = ('塔可羁绊及事件加成未知；以下仅展示来源基础效果。'
                                '实际触发概率和未编成时真实行为未知；池内权重为练习假设，台服未验证。')
                item['choices'][0]['effect'] = dict(stats=[0,10,0,10,0])
                item['choices'][1]['effect'] = dict(hp=10, stats=[0,0,5,0,0])
            elif len(self.cards) != 6:
                item['note'] += ' 非六卡入池仅为练习假设；实际触发概率和编成条件未知。'
        item.pop('automatic_effect', None)
        item.pop('automatic_effect_note', None)
        if 'positive_condition_practice' in item:
            item['choices'] = [self._positive_condition_choice_view(choice) for choice in item['choices']]
        if item['automatic']:
            choices = item['choices']
            direct_fields = {'max_hp', 'hp', 'mood', 'stats', 'pt', 'bond',
                             'card_bond', 'hint', 'condition', 'unlock',
                             'pioneer', 'boost', 'unique_gain', 'clear_known_bad'}
            if len(choices) == 1 and isinstance(choices[0], dict):
                choice = choices[0]
                effect = choice.get('effect')
                if 'positive_condition_practice' in item and isinstance(effect, dict):
                    spec = effect.get('random_condition')
                    if isinstance(spec, dict) and spec.get('probability_basis') == positive_conditions.BASIS:
                        effect = {key: value for key, value in effect.items() if key != 'random_condition'}
                    elif choice.get('rate_model') == positive_conditions.BASIS:
                        alternatives = [row['effect'] for row in choice['outcomes']]
                        effect = {key: value for key, value in alternatives[0].items() if key != 'condition'
                                  and all(key in row and row[key] == value for row in alternatives[1:])}
                        if effect:
                            item['automatic_effect'] = copy.deepcopy(effect)
                            item['automatic_effect_note'] = '各结果共有的候选效果；状态按独立列出的练习概率结算。'
                if (isinstance(effect, dict) and set(effect) <= direct_fields and
                        item.get('seasonal_reference', {}).get('status') != 'unknown' and
                        set(choice) <= {'label', 'effect'} and
                        self._preview_reference_consistent(item, effect)):
                    item['automatic_effect'] = copy.deepcopy(effect)
                    item['automatic_effect_note'] = (
                        '自动结算前的选定候选效果字段，不可由玩家选择；并非实际变化，'
                        '体力、属性、羁绊等可能受上限或当前状态影响。来源选定与未验证信息见事件说明。')
            if (item['title'] in ('塔可外出第1次', '塔可外出第2次') and
                    len(item['choices']) == 1 and
                    item['choices'][0].get('outcome_kind') == 'unknown_common'):
                candidates = copy.deepcopy(item['choices'][0]['outcomes'])
                item['source_disagreements'] = candidates
                item['note'] += ' 来源候选（仅供参考，不可选择）：' + '；'.join(
                    candidate['label'] for candidate in candidates)
            item['choices'] = []
        return item

    def _positive_condition_practice_enabled(self):
        # Acupuncture already includes the full probability of Charming in its success branch.
        if self.pending_events and self.pending_events[0].get('kind') == 'jp_acupuncture':
            return False
        config = self._config()
        return config is not None and config.episode_behavior == OPTIONAL_G1_TOP3_V4

    @staticmethod
    def _positive_condition_choice_view(choice):
        if not isinstance(choice.get('effect'), dict):
            return choice
        effect = dict(choice['effect'])
        fixed = positive_conditions.identity(effect.get('condition'))
        random = positive_conditions.identity(positive_conditions.candidate(effect.get('random_condition')))
        if fixed and ('random_condition' not in effect or random == fixed):
            effect.pop('condition')
            random = fixed
        if random:
            effect['random_condition'] = dict(name=random, probability=positive_conditions.PROBABILITY,
                                              probability_basis=positive_conditions.BASIS, real_probability=None)
        return dict(choice, effect=effect)

    @staticmethod
    def _preview_reference_consistent(item, effect):
        """Only preview source conflicts whose complete reference is known."""
        stages = {'塔可外出第1次': 1, '塔可外出第2次': 2}
        stage = stages.get(item.get('title'))
        if stage is None:
            return 'reference_selection' not in item and 'source_disagreements' not in item

        # The stored event is mutable: a partial `selected` cannot establish
        # its own completeness. Compare it with the original source-model record.
        selected_reference = item.get('reference_selection')
        if (not isinstance(selected_reference, dict) or
                selected_reference.get('status') != 'community_reference_TW_unverified'):
            return False
        reference = events.outing(stage)
        for field in ('source', 'reference_selection', 'source_disagreements'):
            if not _strict_plan_equal(item.get(field), reference[field]):
                return False

        disagreement = reference['source_disagreements'][0]
        selected, reported = disagreement['selected'], disagreement['reported']
        stat_indices = {'speed': 0, 'stamina': 1, 'power': 2, 'guts': 3, 'wisdom': 4}
        stats = effect.get('stats')
        if not isinstance(stats, list) or len(stats) != 5:
            return False
        # An alternative's stat is mutually exclusive when the chosen source
        # does not list it; unrelated stats are outside this disagreement.
        for key in (set(selected) | set(reported)) & set(stat_indices):
            if not _strict_plan_equal(stats[stat_indices[key]], selected.get(key, 0)):
                return False
        if 'hint' in selected and not _strict_plan_equal(effect.get('hint'), selected['hint']):
            return False
        return True

    @staticmethod
    def _condition_identity(name):
        # Compare known aliases without rewriting legacy saves.
        aliases = {'練習上手◯':'练习上手', '練習上手◎':'练习上手◎',
                   '練習下手':'练习下手', '練習ベタ':'练习下手',
                   '幸運体質':'幸运体质', '幸運體質':'幸运体质', '懒散':'なまけ癖', '懶散':'なまけ癖'}
        return aliases.get(name, name)

    def _clear_known_bad(self):
        cleared = {'练习下手', '太り気味', '夜ふかし気味'}
        self.conditions.difference_update(x for x in tuple(self.conditions)
                                          if self._condition_identity(x) in cleared)

    def _grant_condition(self, name):
        self._reporter_observe_condition(name)
        condition = self._condition_identity(name)
        lucky_names = ('幸运体质', '幸運体質', '幸運體質')
        bad = {'练习下手', '夜ふかし気味', 'なまけ癖', '肌あれ', '太り気味', '片頭痛'}
        if condition == '幸运体质' and any(x in self.conditions for x in lucky_names):
            return True
        # Duplicate bad status is assumed not to consume luck; live semantics unknown.
        existing = {self._condition_identity(x) for x in self.conditions}
        if condition in bad and condition in existing:
            return True
        if condition in bad and any(x in self.conditions for x in lucky_names):
            self.conditions.difference_update(lucky_names)
            self._preview_cache = None
            self.log.append(f'幸运体质抵消了候选状态{condition}，幸运体质消失。')
            return False
        if condition in ('练习上手', '练习上手◎', '练习下手'):
            self.conditions.difference_update(x for x in tuple(self.conditions)
                                              if self._condition_identity(x) in ('练习上手', '练习上手◎', '练习下手'))
        self.conditions.add(condition)
        self._preview_cache = None
        return True

    def resolve_automatic_event(self):
        self._resolve_event(0, 'automatic', automatic=True)

    def choose_event(self, index, *, selected_by='manual'):
        self._resolve_event(index, selected_by)

    @contextmanager
    def _transaction_guard(self):
        """Snapshot step, event and clinic state. Only log has an append-only prefix."""
        orig_keys = list(self.__dict__.keys())
        rng = self.rng
        rng_state = rng.getstate()
        memo = {id(rng): rng}
        log = self.__dict__.get('log')
        if isinstance(log, list):
            orig_log = log
            saved_log_len = len(orig_log)
            # Residual fields may also hold a reference to the original log.
            memo[id(orig_log)] = orig_log
            residual = {k: v for k, v in self.__dict__.items() if k != 'log'}
        else:
            orig_log = saved_log_len = None
            residual = dict(self.__dict__)
        residual_snapshot = copy.deepcopy(residual, memo)
        try:
            yield
        except Exception:
            if orig_log is not None:
                del orig_log[saved_log_len:]
            self.__dict__.clear()
            for k in orig_keys:
                self.__dict__[k] = orig_log if k == 'log' and orig_log is not None else residual_snapshot[k]
            rng.setstate(rng_state)
            raise

    def _resolve_event(self, index, selected_by, *, automatic=False):
        self._require_no_race_pending()
        self._require_card_instances()
        # 分类也会改写队首；将入口检查、结算及后续回合推进一起纳入事务。
        with self._transaction_guard():
            self._reporter_check()
            return self._resolve_event_impl(index, selected_by, automatic=automatic)

    def _resolve_event_impl(self, index, selected_by, *, automatic=False):
        if self.pending_events and self.pending_events[0].get('kind') == 'jp_acupuncture':
            return tw_kernel.resolve_acupuncture(self, index, selected_by, automatic)
        if self.pending_events and self.pending_events[0].get('kind') == 'jp_extra_training':
            return tw_kernel.resolve_extra_training(self, index, selected_by, automatic)
        if self.pending_events and self.pending_events[0].get('kind') == 'training_injury':
            return tw_kernel.resolve_injury(self, index, selected_by, automatic)
        if tw_events.resolve(self, index, selected_by, automatic=automatic):
            return
        current = self._classified_pending()
        if automatic and not current.get('automatic'):
            raise ValueError('此事件需要玩家选择。')
        if not automatic and current.get('automatic'):
            raise ValueError('此事件没有玩家选项，不能指定结果。')
        # Legacy saved automatic events can contain classified outcome groups.
        # Settle from current state, never reinterpret them as player choices.
        title = current.get('title', '')
        if automatic and (current.get('kind') == 'scenario_ending_conflict' or
                          title in ('圣诞事件时间存在来源冲突', '情人节：粉丝条件是否满足？',
                                    '粉丝感谢祭：条件是否满足？', '圣诞：粉丝条件是否满足？')):
            self._resolve_legacy_condition_event(current)
            return
        if type(index) is not int or not 0 <= index < len(current['choices']):
            raise ValueError('事件选项无效。')
        if event_dispatch.is_effect_item(current):
            return self._settle_content_effect(current, index, selected_by)
        if current.get('kind') == 'island_choice':
            return self._resolve_island_choice(current, index, selected_by)
        positive_practice = self._positive_condition_practice_enabled()
        if positive_practice:
            current = events.current_positive_condition_effects(current)
        choice_index = index
        choice = current['choices'][index]
        race_choice_record = None
        race_choice_contract = {}
        if current.get('kind') == 'chrono_optional_g1_choice':
            matches = [r for r in self.race_results if r.get('turn') == current.get('race_turn')
                       and r.get('race_id') == current.get('race_id')]
            if (len(matches) != 1 or matches[0].get('choice_status') != 'pending'
                    or self.turn != current.get('race_turn') or not self.turn_in_progress):
                raise ValueError('比赛选项记录缺失、已处理或身份不符，保持待处理。')
            race_choice_record = matches[0]
            config = self._config()
            top3 = config is not None and config.episode_behavior == OPTIONAL_G1_TOP3_V4
            if top3 != ('choice_rule' in current) or (top3 and (
                    not optional_g1.is_top3_preview(current)
                    or not _strict_plan_equal(current['race_rank'], race_choice_record.get('rank'))
                    or race_choice_record.get('key') is not None or self.goal or self.ura_stage)):
                raise ValueError('比赛选项的规则或练习结算名次不符，保持待处理。')
            if top3:
                race_choice_contract = dict(race_rank=current['race_rank'], choice_rule=current['choice_rule'])
        if current.get('kind') == 'tucker_classic_new_year':
            card, slot = self._tucker_card_status()
            already = any(r.get('kind') == 'tucker_classic_new_year' or
                          r.get('event') == current['title'] for r in self.event_outcomes)
            already = already or any(line.startswith(f"事件 {current['title']}：") for line in self.log)
            if (already or card is not True or slot != current.get('tucker_slot') or
                    self.turn != 25 or getattr(self, 'friend_unlocked', None) is not True):
                self.pending_events.pop(0)
                if not already:
                    self.event_outcomes.append(dict(event=current['title'], kind='tucker_classic_new_year',
                        status='unknown', selected=None, selected_by='automatic', probability=None,
                        source=current.get('source'), candidates=copy.deepcopy(current['choices']),
                        applied_effect={}, reason='结算时卡身份、位置或日期不足，未发奖。'))
                self.log.append(f"事件 {current['title']}：重复或条件未知，未重复发奖。")
                if not self.pending_events and not self.done:
                    if self.turn_in_progress:
                        self._complete_turn()
                    elif not self.final_shop:
                        self.roll_positions()
                return
        event_id = current.get('random_event_id')
        # Recognise historical titles too: incomplete legacy records cannot
        # establish whether rewards were already applied.
        fan_names = ('ファンレター', '粉丝来信', '粉絲來信')
        fan_item = (current.get('kind') == 'fan_letter_practice' or
                    event_id == 'fan_letter_practice_v1' or
                    any(name in title for name in fan_names))
        if fan_item:
            prior = any(isinstance(r, dict) and (
                r.get('random_event_id') == 'fan_letter_practice_v1' or
                r.get('kind') == 'fan_letter_practice' or
                any(name in str(r.get('event', '')) for name in fan_names))
                for r in self.event_outcomes)
            prior = prior or any(any(name in str(line) for name in fan_names) and
                                 str(line).startswith(('事件 ', '事件结果 ')) for line in self.log)
            ref = events.fan_letter()
            valid = all(current.get(k) == ref[k] for k in
                        ('title', 'kind', 'random_event_id', 'source', 'choices'))
            if prior or event_id in self.seen_random_events or not valid:
                self.pending_events.pop(0)
                self.seen_random_events.add('fan_letter_practice_v1')
                status = 'duplicate_suppressed' if prior or event_id in self.seen_random_events and valid else 'unknown'
                self.event_outcomes.append(dict(event=title, kind='fan_letter_practice',
                    status=status, selected=None, probability=None, source=current.get('source'),
                    applied_effect={}, reason='旧记录、重复或来源/结构不完整，保守阻断发奖。'))
                self.log.append(f'事件 {title}：旧记录、重复或来源/结构不完整，未发奖。')
                if not self.pending_events and not self.done:
                    if self.turn_in_progress:
                        self._complete_turn()
                    elif not self.final_shop:
                        self.roll_positions()
                return
        # A global legacy ID has no reliable turn identity and protects even
        # a versioned pending item from replay. New items use per-turn keys.
        repeatable = (event_id == 'chrono_training_practice_2' and
                      current.get('repeatable_instance_version') == 1)
        occurrence = current.get('occurrence_turn')
        instance_key = (f'{event_id}:settled:{occurrence}'
                        if type(occurrence) is int and 1 <= occurrence <= 72 else None)
        duplicate = (event_id is not None and event_id in self.seen_random_events) or (
            repeatable and instance_key is not None and instance_key in self.seen_random_events)
        if duplicate:
            legacy_ambiguous = event_id == 'chrono_training_practice_2' and event_id in self.seen_random_events
            if legacy_ambiguous:
                self.seen_random_events.add(event_id + ':legacy_ambiguous_blocked')
            # A duplicate already in the queue must not pay twice or block the
            # episode. Different IDs, including events sharing a title, remain distinct.
            self.pending_events.pop(0)
            self.event_outcomes.append(dict(event=current['title'], kind='duplicate_random_event',
                                            random_event_id=event_id, status='duplicate_suppressed',
                                            selected=None, selected_by=selected_by, probability=None,
                                            source=current.get('source'), applied_effect={},
                                            reason=('旧全局ID无法确定发生回合，保守阻断结算。' if legacy_ambiguous
                                                    else '该随机事件ID已有处理记录，本次未重复结算。')))

            self.log.append(f"事件 {current['title']}：重复随机事件ID {event_id}，跳过结算。")
            if not self.pending_events and not self.done:
                if self.turn_in_progress:
                    self._complete_turn()
                elif not self.final_shop:
                    self.roll_positions()
            return
        if current.get('kind') == 'chrono_training_practice' and (
                type(current.get('occurrence_turn')) is not int or
                not 1 <= current['occurrence_turn'] <= 72 or
                type(current.get('training_action')) is not int or
                current['training_action'] not in range(5)):
            self.pending_events.pop(0)
            self.seen_random_events.add(event_id)
            if event_id == 'chrono_training_practice_2':
                # Do not infer an unknown occurrence from the current turn.
                self.seen_random_events.add(event_id + ':legacy_ambiguous_blocked')
            self.event_outcomes.append(dict(event=title, kind='chrono_training_practice', status='unknown',
                selected=None, probability=None, applied_effect={}, reason='训练回合或属性未知，未发奖。'))
            self.log.append('事件 '+title+'：训练回合或属性未知，未发奖。')
            if not self.pending_events and self.turn_in_progress:
                self._complete_turn()
            return
        if current.get('kind') == 'scenario_ending_conflict':
            self._choose_ending_rule(choice.get('ending_rule'))
            return
        tucker_kind = current.get('legacy_tucker_candidate', {}).get('kind')
        tucker_normal = tucker_kind == 'guidance' or self._is_tucker_normal(current)
        if current.get('random_event_id') == 28 and not tucker_normal:
            raise ValueError('ID28 事件结构无法核验，保持待处理。')
        e = copy.deepcopy(choice['effect'])
        tucker_slot = None
        if tucker_normal:
            card, candidate_slot = self._tucker_card_status()
            bound = self._binding_valid() and card is True
            tucker_slot = candidate_slot if bound else None
            if not bound:
                binding = getattr(self, '_card_bond_binding', None)
                if type(binding) is dict:
                    binding['valid'] = False
                e = ([dict(stats=[0,10,0,10,0]),
                      dict(hp=10, stats=[0,0,5,0,0])][index])
            else:
                e.pop('bond', None)
            tucker_record = dict(event=title, kind='tucker_normal',
                status='reference_estimate' if bound else 'unknown', selected=True,
                selected_by=selected_by, choice=choice['label'], probability=None,
                bond_status='bound' if bound else 'unknown',
                enhancement_status='reference_estimate' if bound else 'unknown',
                card_slot=tucker_slot, source=current.get('source'),
                applied_effect=copy.deepcopy(e), bond_change=None,
                note='塔可羁绊与加成依当前快照核验；未知不视为零。台服未验证。')
            self.event_outcomes.append(tucker_record)
            if not bound:
                self.log.append('塔可普通事件：羁绊与加成未知；仅结算来源基础效果。')
        supported = {'max_hp','hp','mood','stats','pt','bond','card_bond','hint','condition','unlock',
                     'unlock_occurs','card_event','pioneer','boost','guests','extra_event','random_condition','random_stats',
                     'christmas_turn','unique_gain','clear_known_bad'}
        packed = legacy_dispatch.is_pack_item(current)
        if packed:
            supported.update(('end_chain', 'hints'))
        effects = [e] + [outcome.get('effect', {}) for outcome in choice.get('outcomes', [])]
        unsupported = set().union(*(set(effect) - supported for effect in effects))
        if unsupported:
            raise ValueError('事件含未支持效果，保持待处理：'+', '.join(sorted(unsupported)))
        outcome_record = None
        random_condition_record = None
        random_condition_only = False
        positive_missed = False
        branch_condition = None
        if 'outcomes' in choice:
            alternatives = choice['outcomes']
            common = {}
            rolled_probability = None
            model_details = {}
            if choice['outcome_kind'] == 'random':
                weights = [outcome.get('probability') for outcome in alternatives]
                weighted = bool(alternatives) and all(
                    isinstance(weight, (int, float)) and not isinstance(weight, bool) and weight >= 0
                    for weight in weights) and abs(sum(weights) - 1) <= 1e-6
                if choice.get('rate_model') == 'support_stat' and not weighted:
                    stat_index, better = choice.get('stat_index'), choice.get('better_index')
                    if (type(stat_index) is not int or not 0 <= stat_index < len(self.stats) or
                            len(alternatives) != 2 or type(better) is not int or better not in (0, 1) or
                            any(weight is not None for weight in weights)):
                        raise ValueError('支援卡属性概率模型无效')
                    value = self.display_stats[stat_index]
                    internal_value = self.stats[stat_index]
                    rate, tier = events.support_event_success_rate(value)
                    picked = better if self.rng.randrange(1_000_000) < round(rate * 1_000_000) else 1 - better
                    result = alternatives[picked]
                    status = 'simulated_support_stat_assumption'
                    model_details = dict(simulated_probability=rate if picked == better else 1 - rate,
                                         simulated_success_probability=rate, stat_index=stat_index,
                                         stat_value=value, internal_stat_value=internal_value,
                                         stat_tier=tier, better_result=picked == better)
                elif weighted:
                    ticket = self.rng.randrange(1_000_000)
                    cursor = 0
                    picked = len(alternatives) - 1
                    for index, weight in enumerate(weights):
                        cursor += int(round(weight * 1_000_000))
                        if ticket < cursor:
                            picked = index
                            break
                    result = alternatives[picked]
                    rolled_probability = weights[picked]
                    if positive_practice and choice.get('rate_model') == positive_conditions.BASIS:
                        status = 'practice_assumption'
                        model_details = dict(probability_basis=positive_conditions.BASIS, real_probability=None,
                                             positive_condition_probability=positive_conditions.PROBABILITY)
                    elif choice.get('rate_model') == 'friend_extrapolation':
                        status = 'simulated_assumption'
                        model_details = dict(simulated_probability=rolled_probability,
                                             probability_basis='塔可训练后事件已触发',
                                             rate_source=events.RATE_SOURCE,
                                             confidence='通用友人社区估计外推，塔可及无人岛台服未验证')
                    else:
                        status = 'community_approximate'
                else:
                    result = self.rng.choice(alternatives)
                    status = 'simulated_uniform_probability_unknown'
                e.update(copy.deepcopy(result['effect']))
                branch_condition = positive_conditions.identity(result['effect'].get('condition'))
                selected = result['label']
            else:
                status, selected = 'unknown', None
                if choice['outcome_kind'] == 'unknown_common' and alternatives:
                    first = alternatives[0]['effect']
                    common = {key: copy.deepcopy(value) for key, value in first.items()
                              if all(key in alt['effect'] and alt['effect'][key] == value
                                     for alt in alternatives[1:])}
                    e.update(common)
            if fan_item:
                status = 'simulated_uniform_probability_unknown'
                common = dict(mood=1, pt=30)
                model_details.update(note='解除或保留以等概率模拟，纯练习假设；真实概率和台服适用性未知。', simulated_probability=0.5)
            self.event_outcomes.append(dict(event=current['title'], choice=choice['label'], status=status,
                                            selected=selected, source=current.get('source'), selected_by=selected_by,
                                            candidates=copy.deepcopy(alternatives), probability=rolled_probability,
                                            common_effect=copy.deepcopy(common), **model_details))
            outcome_record = self.event_outcomes[-1]
            # Result labels describe a drawn candidate, not necessarily the settled status.
            display_selected = ('抽中候选 ' + selected.replace('获得', '候选状态为')
                                if selected and 'condition' in e else selected)
            if status == 'practice_assumption':
                self.log.append(f"事件结果 {current['title']}：{display_selected}。{positive_conditions.NOTE}")
            elif status == 'community_approximate':
                self.log.append(f"事件结果 {current['title']}：{display_selected}。大约{rolled_probability * 100:g}%，社区近似，不是官方公布值。")
            elif status == 'simulated_assumption':
                self.log.append(f"事件结果 {current['title']}：{display_selected}。事件已触发后的{rolled_probability * 100:g}%为通用友人社区数字外推到塔可的练习假设，无人岛台服未验证；来源 {events.RATE_SOURCE}。")
            elif status == 'simulated_support_stat_assumption':
                self.log.append(f"事件结果 {current['title']}：{display_selected}。按卡片属性推广的练习假设，较好结果约{rate * 100:g}%；真实概率未知。")
            elif status == 'simulated_uniform_probability_unknown' and fan_item:
                detail = ('医疗独立入口未建模。' if vars(self).get('laziness_training_enabled') is True
                          else '懒散训练和医疗效果未建模。')
                if 'clinic_practice' in vars(self):
                    clinic = vars(self)['clinic_practice']
                    probability = clinic.get('probability') if type(clinic) is dict else None
                    rate = (f'{probability * 100:g}%' if training._clinic_probability_valid(probability)
                            else '未知')
                    lazy = ('懒散训练已启用练习假设；' if vars(self).get('laziness_training_enabled') is True
                            else '懒散训练未建模；')
                    detail = lazy + f'医疗练习已启用，成功概率 {rate} 为练习设定，真实概率未知。'
                self.log.append(f'事件结果 {current["title"]}：{display_selected}；等概率仅为练习假设，真实概率未知；' + detail)
            elif status == 'simulated_uniform_probability_unknown' and current.get('kind') == 'chrono_training_practice':
                self.log.append(f"事件结果 {current['title']}：{display_selected}。分支概率未知，本次为练习假设，不是实测概率。")
            elif status == 'simulated_uniform_probability_unknown':
                self.log.append(f"事件结果 {current['title']}：{display_selected}。没有查到固定百分比，这次按等概率抽，不是官方值。")
            else:
                self.log.append(f"事件结果 {current['title']}：来源或条件有分歧，分歧部分没有发放。")
        fixed_positive = positive_conditions.identity(e.get('condition')) if positive_practice else None
        positive_already_rolled = (fixed_positive and fixed_positive == branch_condition
                                   and fixed_positive in positive_conditions.preweighted(choice))
        for key in ('random_condition', 'random_stats'):
            if key not in e:
                continue
            spec = e.pop(key)
            if key == 'random_condition':
                name = positive_conditions.candidate(spec)
                practice_name = positive_conditions.identity(name) if positive_practice else None
                if isinstance(spec, dict):
                    probability = spec.get('probability')
                    if (not isinstance(name, str) or isinstance(probability, bool) or
                            not isinstance(probability, (int, float)) or not 0 <= probability <= 1):
                        raise ValueError('随机状态概率无效')
                if practice_name and practice_name == fixed_positive:
                    continue  # The two fields describe the same status opportunity.
                if practice_name or isinstance(spec, dict):
                    if practice_name:
                        probability = positive_conditions.PROBABILITY
                        selected = positive_conditions.draw(self.rng)
                        positive_missed = not selected
                        details = dict(probability_basis=positive_conditions.BASIS, real_probability=None)
                        status = 'practice_assumption'
                    else:
                        selected = self.rng.randrange(1_000_000) < int(round(probability * 1_000_000))
                        details = {}
                        status = 'community_approximate'
                    if selected and 'condition' not in e:
                        # Preserve the legacy single-random applied_effect representation.
                        e['condition'] = name
                        random_condition_only = True
                    self.event_outcomes.append(dict(event=current['title'], choice=choice['label'], status=status,
                                                    selected=selected, source=current.get('source'), selected_by=selected_by,
                                                    probability=probability, kind=key, **details))
                    random_condition_record = self.event_outcomes[-1]
                    random_condition_record.update(condition_candidate=name, condition_drawn=selected,
                                                   condition_granted=False, condition_blocked=False)
                    chance_note = (positive_conditions.NOTE if practice_name else
                                   f"大约{probability * 100:g}%，社区近似，不是官方公布值。")
                    self.log.append(f"事件随机状态 {current['title']}：{'抽中' if selected else '未抽中'}候选{name}。{chance_note}")
                else:
                    self.event_outcomes.append(dict(event=current['title'], choice=choice['label'], status='no_published_rate',
                                                    selected=None, source=current.get('source'), selected_by=selected_by,
                                                    probability=None, kind=key))
                    self.log.append(f"事件随机状态 {current['title']}：没有查到社区数字，不按五五开发放。")
                continue
            selected = sorted(self.rng.sample(range(5), spec['count']))
            base = e.get('stats', [0]*5)
            e['stats'] = [v + (spec['value'] if i in selected else 0) for i, v in enumerate(base)]
            self.event_outcomes.append(dict(event=current['title'], choice=choice['label'], status='simulated_uniform_probability_unknown',
                                            selected=selected, source=current.get('source'), selected_by=selected_by, probability=None, kind=key))
            self.log.append(f"事件随机结果 {current['title']}：抽中{selected}，每项{spec['value']:+}。在指定项数里等概率抽取。")
        if 'seasonal_reference' in current:
            seasonal = current['seasonal_reference']
            self.event_outcomes.append(dict(event=current['title'], kind='chrono_history_season',
                turn=seasonal['turn'], status=seasonal['status'], selected_by='automatic',
                probability=None, source=seasonal['source'], candidates=copy.deepcopy(seasonal['candidates']),
                applied_effect=copy.deepcopy(e)))
        if race_choice_record is not None:
            race_choice_record.update(choice_status='settled', choice_index=index,
                                      choice_label=choice['label'], choice_selected_by=selected_by,
                                      choice_hp=e.get('hp'), hint_status='unknown')
            self.event_outcomes.append(dict(event=current['title'], kind='chrono_optional_g1_choice',
                race_turn=current['race_turn'], race_id=current['race_id'], choice=choice['label'],
                choice_index=index, selected_by=selected_by, status='practice_assumption',
                probability=None, applied_effect=copy.deepcopy(e), hint_status='unknown',
                source=current.get('source'), note='提示是否获得及提示池未知，未发放；台服未核实。',
                **race_choice_contract))
        if (legacy_dispatch.uses_instances(self) and tucker_kind is None
                and ('bond' in e or 'unlock' in e)):
            raise ValueError('塔可效果缺少已复核实例，保持待处理。')
        bound_card = legacy_dispatch.is_item(current)
        if legacy_dispatch.uses_instances(self) and not bound_card and 'card_bond' in e:
            raise ValueError('支援卡羁绊效果缺少已复核实例，保持待处理。')
        self.pending_events.pop(0)
        if tucker_kind is not None:
            legacy_dispatch.mark_tucker_settled(self, current)
        if bound_card:
            support_result = None
            if packed:
                support_result = dict(event=title, level=self.cards[current['legacy_card_slot']]['level'],
                                      choice_index=choice_index, outcome_index=(
                                          alternatives.index(result) if 'outcomes' in choice else None),
                                      end_chain=e.get('end_chain', False))
            legacy_dispatch.mark_settled(self, current, support_result=support_result)
        elif current.get('random_event_id') is not None:
            if not repeatable:
                self.seen_random_events.add(current['random_event_id'])
            if event_id == 'chrono_training_practice_2' and instance_key:
                self.seen_random_events.add(instance_key)
        self.max_hp = min(120,self.max_hp+e.get('max_hp',0))
        self.hp_add(e.get('hp',0))
        self.mood = max(1,min(5,self.mood+e.get('mood',0)))
        self.add_stats(e.get('stats',[]))
        self.skill_pt += e.get('pt',0)
        self.unique_level_delta += e.get('unique_gain',0)
        if fan_item and outcome_record is not None and outcome_record['selected'] == '练习假设：解除懒散':
            self.conditions.difference_update(x for x in tuple(self.conditions)
                                              if self._condition_identity(x) == 'なまけ癖')
            self._preview_cache = None
        if e.get('clear_known_bad'):
            self._clear_known_bad()
            self._preview_cache = None
        if 'christmas_turn' in e:
            self.christmas_turn=e['christmas_turn']
            if self.turn==self.christmas_turn:
                self._queue_or_apply_festival(events.christmas(), self.turn)
        if tucker_normal and tucker_slot is not None:
            before_bond = self.bonds[tucker_slot]
            self._set_bond(tucker_slot, min(100, before_bond + 5))
            tucker_record['bond_change'] = dict(slot=tucker_slot, before=before_bond,
                                                after=self.bonds[tucker_slot],
                                                delta=self.bonds[tucker_slot] - before_bond)
        if 'bond' in e and tucker_kind is not None:
            tucker_target = current['legacy_tucker_slot']
            self._set_bond(tucker_target, max(0, min(100, self.bonds[tucker_target] + e['bond'])))
        elif 'bond' in e and current.get('kind') == 'tucker_classic_new_year':
            self._set_bond(slot, max(0, min(100, self.bonds[slot] + e['bond'])))
        elif 'bond' in e and len(self.bonds)>5:
            self._set_bond(5, max(0,min(100,self.bonds[5]+e['bond'])))
        if 'card_bond' in e and (bound_card or 'card_index' in current):
            i = current['legacy_card_slot'] if bound_card else current['card_index']
            self._set_bond(i, max(0,min(100,self.bonds[i]+e['card_bond'])))
        if 'hint' in e:
            name, level = e['hint']
            self.add_hint(name,level)
        for name, level in e.get('hints', ()):
            self.add_hint(name, level)
        condition_blocked = False
        random_selected = random_condition_record is not None and random_condition_record['selected']
        if outcome_record is not None and 'condition' not in e and not random_selected:
            outcome_record.update(condition_candidate=None, condition_drawn=False,
                                  condition_granted=False, condition_blocked=False)
        # Practice assumption only: fixed first, then drawn random; real order unknown.
        condition_candidates = []
        if 'condition' in e and not random_condition_only:
            condition_candidates.append(('fixed', e['condition']))
        if random_selected:
            condition_candidates.append(('random', random_condition_record['condition_candidate']))
        for condition_source, condition_name in condition_candidates:
            practice_name = positive_conditions.identity(condition_name) if positive_practice else None
            identity = practice_name or self._condition_identity(condition_name)
            already = any((positive_conditions.identity(x) if practice_name else self._condition_identity(x))
                          == identity for x in self.conditions)
            drawn = (positive_conditions.draw(self.rng)
                     if condition_source == 'fixed' and fixed_positive and not positive_already_rolled
                     else True)
            accepted = drawn and self._grant_condition(identity if practice_name else condition_name)
            blocked = drawn and not accepted
            positive_missed = positive_missed or not drawn
            if not drawn:
                e.pop('condition')
            condition_blocked = condition_blocked or blocked
            resolution = dict(condition_candidate=condition_name, condition_drawn=drawn,
                              condition_granted=accepted and not already,
                              condition_blocked=blocked, condition_already_present=already)
            if outcome_record is not None and (condition_source == 'fixed' or random_condition_only):
                outcome_record.update(resolution)
            if condition_source == 'random':
                random_condition_record.update(resolution)
            if practice_name:
                resolution.update(probability=positive_conditions.PROBABILITY,
                                  probability_basis=positive_conditions.BASIS, real_probability=None)
            self.event_outcomes.append(dict(event=current['title'], kind='condition_resolution',
                                            selected_by=selected_by, **resolution))
            self.log.append(f"事件状态结算 {current['title']}：{condition_name}，" +
                            ('未抽中（本地练习10%，台服实际概率未知）' if not drawn else
                             '被幸运体质抵消' if blocked else
                             '原已持有，本次未新增' if already else '实际赋予'))
        if e.get('unlock'):
            self.friend_unlocked = True
        if e.get('unlock_occurs') is True:
            self._queue_tucker_event('unlock', front=True)
        if 'card_event' in e:
            i = e['card_event']
            if legacy_dispatch.uses_instances(self):
                legacy_dispatch.queue_followup(self, 'chain', i)
            else:
                self.pending_events.insert(0,events.card_event(i,self.card_event_stages[i]))
        if 'extra_event' in e:
            pool = extra_events.CARD_NORMAL + extra_events.CHARACTER_EVENTS
            i = e['extra_event']
            if legacy_dispatch.uses_instances(self) and (type(i) is not int or not 0 <= i < len(pool)):
                raise ValueError('支援卡后续事件模板索引无效。')
            if legacy_dispatch.uses_instances(self) and i < len(extra_events.CARD_NORMAL):
                legacy_dispatch.queue_followup(self, 'normal', i)
            elif legacy_dispatch.uses_instances(self) and i == 28:
                self._queue_tucker_event('guidance', front=True)
            else:
                queued = copy.deepcopy(pool[i])
                if i == 28:
                    queued['random_event_id'] = 28
                self.pending_events.insert(0, queued)
        if not bound_card and 'card_index' in current and current.get('category') is None:
            self.card_event_stages[current['card_index']] += 1
        if e.get('pioneer'):
            self.add_pioneer(e['pioneer'])
        if e.get('boost'):
            self.boost = [b+e['boost'] for b in self.boost]
        if e.get('guests'):
            count = min(e['guests'], self._guest_capacity())
            self.guest_types.extend(self.rng.randrange(5) for _ in range(count))
        if current.get('kind') == 'tucker_classic_new_year':
            self.event_outcomes.append(dict(event=current['title'], kind='tucker_classic_new_year',
                status='reference_estimate', selected=True, selected_by='automatic', probability=None,
                source=current.get('source'), applied_effect=copy.deepcopy(e), card_slot=slot,
                note='第25回合前已开放外出的满凸无人岛参考；时序为练习假设，台服未实测。'))
        choice_label = choice['label'].replace('获得', '候选状态为') if condition_blocked else choice['label']
        self.log.append(f"事件 {current['title']}：{choice_label}" +
                        ('（状态已抵消，其他效果照常结算）' if condition_blocked else
                         '（正面状态未抽中，其他效果照常结算）' if positive_missed else ''))
        if not self.pending_events and not self.done:
            if current.get('kind') == 'scenario_ending_conflict':
                self.final_shop = True
            elif self.turn_in_progress:
                self._complete_turn()
            elif not self.final_shop:
                self.roll_positions()

    def _settle_content_effect(self, item, index, selected_by):
        """Apply only the verified authored effect inside the choice transaction."""
        if type(selected_by) is not str or not selected_by:
            raise ValueError('资料事件缺少选择来源。')
        choice = item['choices'][index]
        effect = choice['effect']
        slot = item.get('card_index')
        if 'card_bond' in effect and (slot is None or not self._binding_valid()):
            raise ValueError('资料事件的羁绊实例无法核验，保持待处理。')
        applied = {}
        if 'hp' in effect:
            before = self.hp
            self.hp_add(effect['hp'])
            applied['hp'] = self.hp - before
        if 'mood' in effect:
            before = self.mood
            self.mood = max(1, min(5, self.mood + effect['mood']))
            applied['mood'] = self.mood - before
        if 'stats' in effect:
            before = self.stats.copy()
            self.add_stats(effect['stats'])
            applied['stats'] = [after - old for after, old in zip(self.stats, before)]
        if 'pt' in effect:
            self.skill_pt += effect['pt']
            applied['pt'] = effect['pt']
        if 'card_bond' in effect:
            before = self.bonds[slot]
            self._set_bond(slot, max(0, min(100, before + effect['card_bond'])))
            applied['card_bond'] = self.bonds[slot] - before
        if 'hint' in effect:
            name, level = effect['hint']
            key = skill_id(name)
            before = max((v for k, v in self.hints.items() if skill_id(k) == key), default=0)
            self.add_hint(name, level)
            applied['hint'] = [key, self.hints[key] - before]
        self._preview_cache = None
        self.pending_events.pop(0)
        event_dispatch.mark_settled(self, item)
        self.event_outcomes.append(dict(
            event=item['title'], kind='content_effect_v1', status='settled',
            event_id=item['event_id'], event_content_version=item['event_content_version'],
            event_owner_kind=item['event_owner_kind'], event_owner_id=item['event_owner_id'],
            event_instance_id=item['event_instance_id'], card_slot=slot,
            random_event_id=item['random_event_id'], choice_id=item['event_choice_ids'][index],
            choice=choice['label'], selected_by=selected_by, source=item['source'],
            source_ids=copy.deepcopy(item['source_ids']), event_trigger=copy.deepcopy(item['event_trigger']),
            requested_effect=copy.deepcopy(effect), applied_effect=applied,
        ))
        self.log.append(f"事件 {item['title']}：{choice['label']}")
        if not self.pending_events and not self.done:
            if self.turn_in_progress:
                self._complete_turn()
            elif not self.final_shop:
                self.roll_positions()

    def friend_outing(self):
        self._require_no_race_pending()
        if (not self._tucker_actions_enabled() or self.camp_training or 6 not in self.legal_actions()
                or not self.friend_unlocked or (self.outing_stage >= 5 and not 3 <= self.turn <= 60)):
            raise ValueError('塔可外出未开放或已完成。')
        self._outing_requested = True
        try:
            self.step(6)
        finally:
            self._outing_requested = False

    def _validated_clinic(self):
        data = vars(self).get('clinic_practice')
        if data is None:
            if 'clinic_practice' in vars(self):
                raise ValueError('Unknown clinic configuration')
            return None
        if (type(data) is not dict or set(data) != {'version', 'probability', 'source', 'history'}
                or type(data['version']) is not int or data['version'] != 1
                or data['source'] != 'simulated_assumption'
                or (data['probability'] is not None and not training._clinic_probability_valid(data['probability']))
                or type(data['history']) is not list):
            raise ValueError('Unknown clinic configuration or history')
        previous = 0
        for item in data['history']:
            if (type(item) is not dict or set(item) != {'turn', 'target', 'success', 'hp_delta'}
                    or type(item['turn']) is not int or not previous < item['turn'] <= self.turn
                    or item['target'] not in training.CLINIC_LAZY_IDENTITIES
                    or type(item['success']) is not bool or type(item['hp_delta']) is not int
                    or not 0 <= item['hp_delta'] <= 20):
                raise ValueError('Invalid clinic history')
            previous = item['turn']
        return data

    def clinic_preview(self, target):
        data = self._validated_clinic()
        allowed = (data is not None and not self._race_pending() and not self.done
                   and not self.final_shop and not self.turn_in_progress and not self.planning
                   and not self.pending_events and not self.goal and self.ura_stage is None
                   and 5 in self.legal_actions()
                   and not any(x['turn'] == self.turn for x in data['history']))
        return training.clinic_preview(self.conditions, target, enabled=allowed, camp=self.camp,
            round_kind='ordinary' if allowed else None,
            success_probability=data['probability'] if data is not None else None)

    def clinic_visit(self, target):
        self._require_no_race_pending()
        self._require_card_instances()
        rng = self.rng
        with self._transaction_guard():
            self._reporter_check()
            preview = self.clinic_preview(target)
            result = training.clinic_result(preview, rng)
            before_hp = self.hp
            self.hp_add(result.hp_delta)
            self.conditions = set(result.conditions)
            self.clinic_practice['history'].append(dict(turn=self.turn, target=target,
                success=result.success, hp_delta=self.hp-before_hp))
            self.log.append(f'Clinic turn {self.turn}: {target}, success={result.success}; simulated assumption.')
            self._preview_cache = None
            self._last_ordinary_outing = False
            self._post_action(None, False, self.friend_event, False, False)
            return result

    def step(self, action, *, race_rank=None, rank_source=None, race_id=None):
        self._require_no_race_pending()
        self._require_card_instances()
        with self._transaction_guard():
            self._reporter_check()
            return self._step_impl(action, race_rank=race_rank, rank_source=rank_source, race_id=race_id)

    def _step_impl(self, action, *, race_rank=None, rank_source=None, race_id=None):
        if type(action) is not int or action not in self.legal_actions():
            raise ValueError('这个按钮现在不能点。' +
                             ('请先处理待处理事件。' if self.pending_events else '必达比赛不能跳过。'))
        if race_id is not None and (action != 7 or self.goal or self.ura_stage):
            raise ValueError('赛事身份只能用于目标外普通比赛。')
        if race_rank is not None or rank_source is not None:
            raise ValueError('育成赛名次须由本场比赛产生。')
        self._preview_cache = None
        self._last_ordinary_outing = action == 6 and not self._outing_requested
        prefix = f'第{self.turn}回合 · {ACTIONS[action]}'
        friend_participated = False
        training_succeeded = False
        refused = False
        friend_was_seen = self.friend_event
        if action < 5:
            p = self.previews()[action]
            ids = [i for i,pos in enumerate(self.positions) if pos==action]
            refused = training.laziness_refuses(p, self.rng)
            outcome = None if refused else training.ordinary_result(action, p['failRate'], self.rng,
                camp_training=self.camp_training, zero_chances=tw_kernel.zero_chances(self, ids))
            if refused:
                self.log.append(prefix + '：懒散拒训，训练无效，体力不变；练习假设，台服未知。')
            elif outcome is training.TrainingResult.SUCCESS:
                training_succeeded = True
                self.add_stats(p['trainValue'])
                self.skill_pt += p['trainValue'][5]
                self.hp_add(p['trainVitalChange'])
                friend_participated = self._participants(ids) is not None
                tw_events.training_hint(self, ids)
                self._npc_click(action)
                if not self.camp_training:
                    self.counts[action] = min(16,self.counts[action]+1)
                self.add_pioneer(p['mj_trainPioneerPt'])
                self.log.append(prefix+'：成功')
            else:
                if outcome is training.TrainingResult.WISDOM_FAILURE:
                    self.hp_add(5)
                    self.log.append(prefix + f'：普通智力训练失败，体力+5、属性不变，不进入受伤事件；日服社区资料，无人岛台服未验证。来源 {events.WISDOM_FAILURE_SOURCE}')
                else:
                    worst = outcome is training.TrainingResult.SEVERE_FAILURE_EVENT
                    self.pending_events.append(tw_kernel.injury(action, worst))
                    settlement = ('，系统再按选项中的练习说明结算。' if self._positive_condition_practice_enabled()
                                  else '，系统再按社区大约概率结算。')
                    injury = '：这次是严重失败。' if worst else '：训练失败。'
                    self.log.append(prefix + injury + '请选择上或下' + settlement)
        elif action == 5:
            gained, night, rate_text = tw_kernel.rest(self.rng)
            self.hp_add(gained)
            night_already = '夜ふかし気味' in self.conditions
            night_granted = self._grant_condition('夜ふかし気味') if night else False
            if night:
                self.event_outcomes.append(dict(event='休息', kind='condition_resolution',
                    condition_candidate='夜ふかし気味', condition_drawn=True,
                    condition_granted=night_granted and not night_already,
                    condition_blocked=not night_granted, condition_already_present=night_already))
            self.log.append(prefix + f'：恢复{gained}体力' + ('，并变得有点熬夜' if night_granted and not night_already else '') + f'。大约{rate_text}，社区近似，不是官方公布值。')
        elif action == 6:
            if self._outing_requested:
                self.outing_stage += 1
                if self.outing_stage <= 5:
                    self._queue_tucker_event('outing', stage=self.outing_stage)
                if self.turn < 61:
                    self._queue_tucker_event('gift', stage=self.outing_stage)
                self.log.append(prefix+f'：塔可外出第{self.outing_stage}次，等待事件选择。')
            elif self.camp_training:
                self.hp_add(40)
                self.mood = min(5, self.mood + 1)
                self._clear_known_bad()
                self._preview_cache = None
                self.log.append('合宿休息解除练习下手、容易发胖和有点熬夜；URA适用为通用规则推断。')
                self.log.append(prefix + '：合宿休息外出，体力+40、心情+1。')
            else:
                n = self.rng.randrange(1000)
                if n < 350:
                    gained, mood, place, rate_text = 0, 2, '卡拉OK', '35%'
                elif n < 650:
                    gained, mood, place, rate_text = 10, 1, '河边散步', '30%'
                elif n < 850:
                    gained, mood, place, rate_text = 10, 1, '神社小吉', '20%'
                elif n < 950:
                    gained, mood, place, rate_text = 20, 1, '神社中吉', '10%'
                else:
                    gained, mood, place, rate_text = 30, 1, '神社大吉', '5%'
                self.hp_add(gained)
                self.mood = min(5, self.mood + mood)
                self.log.append(prefix + f'：{place}，体力+{gained}、心情+{mood}。大约{rate_text}，社区近似，不是官方公布值。')
        elif action == 7:
            from practice_room.races.tw_career import run_career_race
            race = run_career_race(self, race_id=race_id)
            if self.failed:
                self.done = True
                self.final_shop = False
                self.log.append(f'目标未达成：{race.get("name")}，名次 {race.get("rank")}。')
                return
        else:
            request, committed_rng = self._island_request_and_rng()
            model = tw_kernel.ticket_preview(request)
            p = self._training_condition_preview(model, 'mj_islandValue')
            self.rng.setstate(committed_rng)
            self.ticket -= 1
            if training.laziness_refuses(p, self.rng):
                self.log.append(prefix+'：懒散拒训，消耗1张券、体力不变；岛训适用为练习假设，台服未知。')
            else:
                self.add_stats(p['mj_islandValue'])
                self.skill_pt += p['mj_islandValue'][5]
                participants = training.island_card_participants(p, len(self.cards))
                friend_participated = self._participants(participants,island=True) is not None
                self.add_pioneer(p['mj_islandPioneerPt'])
                self.log.append(prefix+'：已消耗1张券，不消耗体力')
        self._post_action(action, friend_participated, friend_was_seen, refused, training_succeeded)

    def _post_action(self, action, friend_participated, friend_was_seen, refused, training_succeeded):
        occupied = False
        if self.turn == 72 and action == 7:
            before = len(self.event_outcomes)
            self._settle_chrono_tiara()
            occupied = len(self.event_outcomes) > before
        if action == 6 and self._last_ordinary_outing and not self.camp_training:
            occupied = tw_kernel.crane_offered(self)
        elif action is not None and action not in (6, 7) and not occupied:
            occupied = tw_kernel.queue_acupuncture(self)
        if not occupied and training_succeeded and not self.camp_training and self.turn <= 72:
            occupied = tw_kernel.queue_extra_training(self, action)
        if friend_participated and not occupied:
            if not friend_was_seen:
                occupied = self._queue_tucker_event('first_meeting')
            elif self.rng.random() < 0.10:  # JP Team._PAL_RANDOM_CHANCE for 30257
                occupied = self._queue_tucker_event('training')
        if self._outing_requested:
            occupied = any(item.get('card') == 30257 or item.get('kind') == tw_events.JP_GIFT
                           for item in self.pending_events)
        self.turn_in_progress = True
        if action is not None:
            tw_events.schedule_trainee(self, 'command', action=action, occupied=occupied,
                                       partner_outing=self._outing_requested)
        calendar = tw_kernel.rules().config['calendar']
        tw_events.calendar(self, 'close', checkpoint_due=self.turn in calendar['checkpoint_turns']
                           and self.turn not in self.evaluation_settled_turns, live_pending=self.turn == 72)
        if not self.pending_events:
            self._complete_turn()

    def _record_chrono_hidden_race(self, record):
        """Record only this settlement; never infer victories from old race history."""
        if not self._chrono_events_enabled() or record.get('rank') != 1:
            return
        turn, key, race_id = record.get('turn'), record.get('key'), record.get('race_id')
        goals = {23: 'hanshin_jf', 31: 'oka_sho', 34: 'oaks', 44: 'shuka_sho'}
        optional = {45: 'queen_elizabeth_ii_cup', 57: 'victoria_mile',
                    69: 'queen_elizabeth_ii_cup'}
        wins = getattr(self, 'chrono_hidden_wins', set())
        if goals.get(turn) == key and key is not None:
            wins.add(f'goal:{key}:{turn}')
        if optional.get(turn) == race_id and race_id is not None:
            wins.add(f'race:{race_id}:{turn}')
        self.chrono_hidden_wins = wins

    def _apply_chrono_hidden_event(self, title, stats, points, hints, note):
        awarded = getattr(self, 'chrono_hidden_awarded', set())
        if title in awarded or any(x.get('kind') == 'chrono_hidden_race' and x.get('event') == title
                                   for x in getattr(self, 'event_outcomes', [])):
            return
        self.add_stats([stats] * 5)
        self.skill_pt += points
        for name, level in hints:
            self.add_hint(name, level)
        awarded.add(title)
        self.chrono_hidden_awarded = awarded
        self.event_outcomes.append(dict(event=title, kind='chrono_hidden_race', turn=self.turn,
            status='community_practice_approximate', selected_by='automatic',
            stats_each=stats, skill_points=points, hints=hints, note=note,
            source='https://gamewith.jp/uma-musume/article/show/575593'))
        self.log.append(f'{title}：五维各+{stats}、技能点+{points}、提示{hints}；{note}')

    def _settle_chrono_watch(self):
        if not self._chrono_events_enabled():
            return
        titles = {36: 'もうすぐ『宝塚記念』', 48: 'もうすぐ『有馬記念』'}
        title = titles.get(self.turn)
        if not title:
            return
        awarded = getattr(self, 'chrono_watch_awarded', set())
        if (title in awarded or title in getattr(self, 'chrono_hidden_awarded', set()) or
                any(x.get('event') == title for x in getattr(self, 'event_outcomes', []))):
            return
        before = self.hp
        self.hp_add(20)
        awarded.add(title)
        self.chrono_watch_awarded = awarded
        self.event_outcomes.append(dict(event=title, kind='chrono_watch', turn=self.turn,
            status='practice_reference', selected_by='automatic', hp_gained=self.hp-before,
            race_blocked=True, sources=['https://gamewith.jp/uma-musume/article/show/502422',
                'https://wikiwiki.jp/vip_umamusu/クロノジェネシス【陸離の編纂者】'],
            note='GameWith效果、VIP时点；用户确认无人岛发生。VIP不发生说明针对The Twinkle Legends，社区资料非繁中台服实测。'))
        self.log.append(f'{title}：体力+{self.hp-before}，本回合不可出赛；practice_reference。')

    def _settle_chrono_tiara(self):
        required = {'goal:hanshin_jf:23', 'goal:oka_sho:31', 'goal:oaks:34',
                    'goal:shuka_sho:44', 'race:queen_elizabeth_ii_cup:45',
                    'race:victoria_mile:57', 'race:queen_elizabeth_ii_cup:69'}
        title = '歴史を輝かせるために'
        if (not self._chrono_events_enabled() or self.turn != 72
                or not required <= getattr(self, 'chrono_hidden_wins', set())):
            return
        if title in getattr(self, 'chrono_hidden_awarded', set()) or any(
                x.get('event') == title for x in getattr(self, 'event_outcomes', [])):
            return
        note = ('日服社区练习近似，非台服实测；无人岛是否发生未实证。按七胜参考，'
                '五维及技能点按卡组比赛加成总和向下取整，取整未实测；提示采用+2，'
                '其他来源记Lv3，是否为增量及额外大奖赛条件存在冲突。')
        sources = ['https://wikiwiki.jp/vip_umamusu/クロノジェネシス【陸離の編纂者】',
                   'https://game8.jp/umamusume/698671',
                   'https://game8.jp/umamusume/670480',
                   'https://gamewith.jp/uma-musume/article/show/575593',
                   'https://w.atwiki.jp/aniwotawiki/pages/59092.html',
                   'https://gamewith.jp/uma-musume/article/show/274990']
        cards = getattr(self, 'cards', None)
        hints = [('攻めの姿勢', 2), ('決定打', 2)]
        if (type(cards) is not list or any(type(c) is not dict or
                type(c.get('race')) is not int or c['race'] < 0 for c in cards)):
            for name, level in hints:
                self.add_hint(name, level)
            awarded = getattr(self, 'chrono_hidden_awarded', set())
            awarded.add(title)
            self.chrono_hidden_awarded = awarded
            self.event_outcomes.append(dict(event=title, kind='chrono_hidden_race', turn=self.turn,
                status='unknown', selected_by='automatic', applied=True, sources=sources,
                stats_each=None, skill_points=None, race_bonus_percent=None, hints=hints,
                component_status=dict(stats='unknown', skill_points='unknown', hints='practice_reference'),
                note=note + ' 卡组或比赛加成缺失／无效，属性和技能点未知，不发放、不补发；提示按参考结算一次。'))
            self.log.append(f'{title}：卡组比赛加成未知，属性和技能点未知；两项提示按练习参考各+2。')
            return
        bonus = sum(c['race'] for c in cards)
        stats, points = 15 * (100 + bonus) // 100, 20 * (100 + bonus) // 100
        self.add_stats([stats] * 5)
        self.skill_pt += points
        for name, level in hints:
            self.add_hint(name, level)
        awarded = getattr(self, 'chrono_hidden_awarded', set())
        awarded.add(title)
        self.chrono_hidden_awarded = awarded
        self.event_outcomes.append(dict(event=title, kind='chrono_hidden_race', turn=self.turn,
            status='practice_reference', selected_by='automatic', stats_each=stats, skill_points=points,
            race_bonus_percent=bonus, hints=hints,
            component_status=dict(stats='practice_reference', skill_points='practice_reference', hints='practice_reference'),
            note=note, sources=sources))
        self.log.append(f'{title}：练习参考五维各+{stats}、技能点+{points}、两项提示各+2；{note}')

    def _festival_recorded(self, event, turn):
        title = event['title']
        return (any(r.get('event') == title or
                    (turn in (71, 72) and r.get('kind') == 'christmas_reward_date_unknown')
                    for r in self.event_outcomes) or
                any(entry.startswith(f'事件{title}：基于有限样本粉丝估计')
                    for entry in self.log))

    def _settle_current_christmas(self, festival):
        """Settle once on entry to turn 72, using the pre-action fan estimate."""
        if self.christmas_turn is not None or self._festival_recorded(festival, self.turn):
            return
        episode_behavior = self._config().episode_behavior
        rule = CHRISTMAS_USER_RULE
        fans = self.fans_estimate
        complete = self.fans_complete is True and type(fans) is int and fans >= 0
        condition = fans >= rule['minimum_fans'] if complete else None
        if condition is None:
            status, effect = 'unknown', {}
            note = '粉丝估计不完整：结果未知，暂不发放固有升级或技能点，也不补发。'
        elif condition:
            status = 'user_confirmed_practice'
            effect = dict(unique_gain=rule['success_unique_gain'], pt=rule['success_skill_pt'])
            note = '按用户确认的练习规则，固有等级+1，技能点不变。'
        else:
            status = 'reference_estimate'
            effect = dict(pt=rule['failure_skill_pt'])
            note = '未达12万，固有等级不变；技能点+20沿用旧练习参考，失败奖励未经用户确认。'

        self.christmas_turn = self.turn
        self.unique_level_delta += effect.get('unique_gain', 0)
        self.skill_pt += effect.get('pt', 0)
        note += ' 粉丝为本地练习估计，台服官方参数未核验。'
        self.event_outcomes.append(dict(
            event=festival['title'], kind='festival_decision', turn=self.turn,
            episode_behavior=episode_behavior, phase='pre_action',
            status=status, selected=condition, condition=condition, selected_by='automatic',
            probability=None, fans_estimate=fans if complete else None,
            source=rule['source_id'],
            sources=[rule['source_id'], events.COMMON_SOURCE, events.CHRONO],
            applied_effect=effect, note=note,
        ))
        self.log.append(f'第{self.turn}回合行动前 · 圣诞：{note}')

    def _queue_or_apply_festival(self, event, turn):
        self._require_no_race_pending()
        title = event['title']
        # Records also protect earlier unknown outcomes and legacy records. Old
        # known branches only wrote the distinctive log entry, so retain that
        # check when loading an older Practice object without a settlement record.
        if self._festival_recorded(event, turn):
            raise ValueError('该节庆事件已判定，不能重复结算。')
        fans = self.fans_estimate if self.fans_complete else None
        bond = self.npc_bond.get('yayoi')
        if turn in (51, 55):
            condition = events.chrono_festival_condition(turn, fans, bond)
        else:
            condition = None if fans is None else fans >= 120000
        if condition is None:
            missing = []
            if fans is None:
                missing.append('粉丝估计不完整')
            if turn == 55 and bond is None:
                missing.append('理事长羁绊未知')
            # The Chrono character page lists Christmas +20 without a choice;
            # the unique level remains unknown if the fan estimate is incomplete.
            common_effect = {'pt': 20} if turn in (71, 72) else {}
            self.skill_pt += common_effect.get('pt', 0)
            self.event_outcomes.append(dict(event=title, kind='festival_decision',
                                            turn=turn, status='unknown', selected=None, selected_by='automatic',
                                            probability=None, source=event['source'],
                                            candidates=copy.deepcopy(event['choices']),
                                            applied_effect=common_effect,
                                            source_conflict_status='unknown' if turn in (71, 72) else None,
                                            sources=[events.CHRONO, events.ISLAND_SOURCE, events.COMMON_SOURCE],
                                            reason=('、'.join(missing) +
                                                    ('；圣诞12万边界有反例，+20能否与升级叠加存在来源冲突'
                                                     if turn in (71, 72) else ''))))
            self.log.append(f"事件{title}：条件未知；仅应用角色页无选项参考效果，来源冲突未裁决，非台服实测。")
            return
        effect = copy.deepcopy(event['choices'][0 if condition else 1]['effect'])
        christmas_conflict = turn in (71, 72)
        if christmas_conflict:
            effect['pt'] = 20
        self.hp_add(effect.get('hp', 0))
        self.mood = max(1, min(5, self.mood + effect.get('mood', 0)))
        self.skill_pt += effect.get('pt', 0)
        self.unique_level_delta += effect.get('unique_gain', 0)
        if effect.get('clear_known_bad'):
            self._clear_known_bad()
            self._preview_cache = None
        record = dict(event=title, kind='festival_decision', turn=turn,
                      status='reference_estimate', selected=condition, selected_by='automatic',
                      condition=condition, probability=None, source=event['source'],
                      applied_effect=copy.deepcopy(effect))
        if christmas_conflict:
            record.update(reason='角色页采用固定技能点+20及粉丝≥12万升级；通用资料写成功升级/失败+20，叠加存在冲突；12万边界有反例，日期来源分歧，台服未知',
                          candidates=copy.deepcopy(event['choices']), source_conflict_status='unknown',
                          sources=[events.CHRONO, events.ISLAND_SOURCE, events.COMMON_SOURCE])
        self.event_outcomes.append(record)
        self.log.append(f"事件{title}：基于有限样本粉丝估计{fans}和理事长羁绊{bond}自动选择{condition}；非实测。")

    def _resolve_legacy_condition_event(self, current):
        title = current.get('title', '')
        if current.get('kind') == 'scenario_ending_conflict':
            record = next((r for r in self.ending_records if r.get('event') == 'scenario_ending'), None)
            if record is None:
                record = dict(event='scenario_ending', status='unknown', applied=False,
                              note='旧结局待处理项缺少结算记录；保留unknown，不推断奖励。')
                self.ending_records.append(record)
            already_logged = any(line.startswith('无人岛结局已按所选社区规则结算一次') for line in self.log)
            if (record.get('status') == 'conflict' and not self.ending_processed
                    and record.get('applied') is False and not already_logged):
                self._apply_automatic_ending(record)
            self.pending_events.pop(0)
            if not self.pending_events and not self.done:
                if self.turn_in_progress:
                    self._complete_turn()
                elif self.turn == 78:
                    self.final_shop = True
            return
        turn = (51 if title.startswith('情人节') else
                55 if title.startswith('粉丝感谢祭') else
                self.turn if self.turn in (71, 72) else 71)
        item = events.fixed(turn) if turn in (51, 55) else events.christmas()
        self.pending_events.pop(0)
        legacy_log = next((entry for entry in self.log
                           if entry.startswith(f"事件{item['title']}：基于有限样本粉丝估计")), None)
        # An existing outcome (including unknown) is never replayed.
        existing = any(r.get('event') == item['title'] or
                       r.get('kind') == 'christmas_reward_date_unknown' and turn in (71, 72)
                       for r in self.event_outcomes)
        if legacy_log is not None and not existing:
            self.event_outcomes.append(dict(event=item['title'], kind='legacy_festival_duplicate',
                turn=turn, status='legacy_log_duplicate_suppressed', selected=None,
                selected_by='automatic', probability=None, applied_effect={},
                source=item.get('source'), legacy_log=legacy_log,
                reason='旧日志显示已判定但结果记录缺失；不推断旧奖励，不重复结算。'))
            self.log.append(f"事件 {item['title']}：旧日志已判定，清除重复待处理事件；旧结果未知。")
        elif not existing:
            if turn in (71, 72):
                self.christmas_turn = 71
            self._queue_or_apply_festival(item, turn)
        if not self.pending_events and not self.done:
            if self.turn_in_progress:
                self._complete_turn()
            elif not self.final_shop:
                self.roll_positions()

    def resolve_race_conflict(self, turn, source, *, selected_by='manual'):
        raise ValueError('历史赛后奖励记录仅供读取；当局奖励已由原生赛事结算。')

    def _settle_ending(self):
        return tw_events.settle_ending(self)

    _REPORTER_SAFE_CONDITIONS = frozenset({
        '练习上手', '练习上手◎', '练习下手', '幸运体质', '太り気味',
        '夜ふかし気味', 'なまけ癖', '肌あれ', '片頭痛', '切れ者',
        '爱娇', '愛嬌◯', '愛嬌○',
    })

    def _reporter_observe_condition(self, name):
        ledger = getattr(self, '_reporter_provenance', None)
        if isinstance(ledger, dict) and (not isinstance(name, str) or
                self._condition_identity(name) not in self._REPORTER_SAFE_CONDITIONS):
            ledger['complete'] = False

    def _reporter_check(self):
        ledger = getattr(self, '_reporter_provenance', None)
        if not isinstance(ledger, dict):
            return False
        bonds, conditions = getattr(self, 'npc_bond', None), getattr(self, 'conditions', None)
        if (ledger.get('version') != 1 or ledger.get('complete') is not True or
                type(ledger.get('value')) is not int or not 0 <= ledger['value'] <= 100 or
                not isinstance(ledger.get('changes'), list) or not isinstance(bonds, dict) or
                type(bonds.get('reporter')) is not int or bonds['reporter'] != ledger['value'] or
                not isinstance(conditions, set)):
            ledger['complete'] = False
            return False
        for condition in conditions:
            self._reporter_observe_condition(condition)
        value, previous_turn = 0, 0
        for change in ledger['changes']:
            if (not isinstance(change, dict) or type(change.get('turn')) is not int or
                    not previous_turn <= change['turn'] <= self.turn or
                    change.get('source') != 'practice_training_plus_7' or
                    type(change.get('before')) is not int or change['before'] != value or
                    type(change.get('after')) is not int or change['after'] != min(100, value+7)):
                ledger['complete'] = False
                return False
            value, previous_turn = change['after'], change['turn']
        if value != ledger['value']:
            ledger['complete'] = False
        return ledger.get('complete') is True

    def _reporter_episode_eligible(self):
        goals, races = getattr(self, 'goal_results', None), getattr(self, 'race_results', None)
        if not isinstance(goals, list) or not isinstance(races, list):
            return False
        expected = self._goal_keys_by_turn()
        if len(goals) != len(expected) or any(not isinstance(g, dict) or
                not isinstance(g.get('key'), str) for g in goals):
            return False
        if any(type(g.get('turn')) is not int for g in goals) or {g['turn'] for g in goals} != set(expected):
            return False
        def first(r, turn, key):
            return (r.get('turn') == turn and r.get('key') == key and
                    r.get('participated') is True and type(r.get('rank')) is int and
                    r['rank'] == 1 and r.get('rank_source') == 'user_first_assumption')
        for goal in goals:
            turn = goal['turn']
            key = expected[turn]
            matching = [r for r in races if isinstance(r, dict) and r.get('turn') == turn]
            if (goal.get('status') != 'passed' or not first(goal, turn, key) or
                    len(matching) != 1 or not first(matching[0], turn, key)):
                return False
        for turn, key in ((74, 'ura_qualifier'), (76, 'ura_semifinal'), (78, 'ura_final')):
            matching = [r for r in races if isinstance(r, dict) and r.get('turn') == turn]
            if (len(matching) != 1 or not first(matching[0], turn, key) or
                    matching[0].get('ura_prior_qualification') != 'known_pass' or
                    matching[0].get('ura_qualification') != 'qualified'):
                return False
        return True

    def _settle_reporter_ending(self, *, prior_ending=None):
        # Local object transaction; public step/event transactions cover the
        # surrounding final turn too. No cross-process concurrency claim.
        state = copy.deepcopy({k: v for k, v in self.__dict__.items() if k != 'rng'})
        rng, rng_state = self.rng, self.rng.getstate()
        try:
            records = self.ending_records
            if any(isinstance(r, dict) and r.get('event') == 'reporter_ending' for r in records):
                return
            if prior_ending is None:
                prior_ending = (getattr(self, 'ending_processed', None) is not False or
                                any(not isinstance(r, dict) or r.get('event') == 'scenario_ending'
                                    for r in records))
            marker = getattr(self, '_reporter_ending_once', None)
            history = getattr(self, 'log', None)
            fresh = (isinstance(marker, dict) and type(marker.get('version')) is int
                     and marker == dict(version=1, state='unprocessed')
                     and isinstance(history, list) and all(isinstance(line, str) for line in history)
                     and not any(line.startswith('记者结局：') for line in history))
            complete = self._reporter_check()
            eligible = (fresh and prior_ending is False and self.turn == 78
                        and self._reporter_episode_eligible())
            bond = self.npc_bond.get('reporter') if complete else None
            note = ('日服社区参考；终局商店前时序为练习近似，台服适用未知；'
                    '名次为用户第一名练习假设，40边界来源有争议。')
            record = dict(event='reporter_ending', status='unknown', applied=False,
                bond=bond, provenance=copy.deepcopy(getattr(self, '_reporter_provenance', None)),
                episode_eligible='practice_first_assumption' if eligible else 'unknown',
                sources=['https://wikiwiki.jp/vip_umamusu/全育成ウマ娘共通イベント',
                         'https://laterabbit.net/umamusume-total-value/'], note=note,
                boundary_40='community_disputed', timing='after_final_race_before_final_shop')
            records.append(record)
            if complete and eligible:
                stat, pt = ((5, 20) if bond >= 90 else (3, 10) if bond >= 70
                            else (0, 10) if bond >= 40 else (0, 5))
                before = self.stats.copy()
                self.add_stats([stat] * 5)
                self.skill_pt += pt
                record.update(status='community_reference_practice', applied=True,
                              reward=dict(stats=[stat]*5, skill_points=pt),
                              actual_stats_delta=[a-b for a, b in zip(self.stats, before)])
            self.log.append('记者结局：'+record['status']+'；'+note)
            # Consume even an unknown decision. The enclosing transaction rolls
            # back both this marker and the award on any exception.
            self._reporter_ending_once = dict(version=1, state='settled')
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(state)
            self.rng = rng
            rng.setstate(rng_state)
            raise

    def _settle_tucker_ending(self, *, episode_eligible):
        if episode_eligible is not True or not self._tucker_actions_enabled():
            return
        if any(r.get('event') == 'tucker_ending' for r in self.ending_records):
            return
        if self.outing_stage < 5:
            self.ending_records.append(dict(event='tucker_ending', status='story_only',
                                            story_id=809049023, applied=False))
            return
        if tw_events.queue_tucker(self, 'ending', front=True):
            # This fixed, single-choice reward follows the last race. Suppress
            # the normal post-event position roll before opening the final shop.
            self.final_shop = True
            self.resolve_automatic_event()
            self.ending_records.append(dict(event='tucker_ending', status='settled',
                                            story_id=809049022, event_id=1442, applied=True))

    def _apply_automatic_ending(self, record):
        final = self.evaluation_great[-1] if len(self.evaluation_great) == 5 else None
        all_great = all(self.evaluation_great) if len(self.evaluation_great) == 5 else None
        result = ura_rules.scenario_ending(final_great=final, all_great=all_great,
                                          rule='final_evaluation')
        record.update(rule='final_evaluation', selected_by='automatic_policy',
                      source_conflict_status='unknown', sources=list(result.sources),
                      note='优先无人岛专页最终评价规则；来源分歧未裁决，台服未实测。')
        self.ending_rule = 'final_evaluation'
        if result.reward is not None:
            self._apply_ending_reward(record, result.reward)
        else:
            record.update(status='unknown', applied=False,
                          candidates=[asdict(c) for c in result.candidates])

    def _apply_ending_reward(self, record, reward):
        if self.ending_processed or record['applied']:
            raise ValueError('无人岛结局已结算。')
        self.add_stats(reward.stats)
        self.skill_pt += reward.skill_points
        if reward.hint:
            self.add_hint(*reward.hint)
        record.update(applied=True, reward=asdict(reward), status='reference')
        self.ending_processed = True
        self.log.append('无人岛结局已按所选社区规则结算一次；非实测。')

    def _choose_ending_rule(self, rule):
        if self.ending_processed or not self.pending_events or self.pending_events[0].get('kind') != 'scenario_ending_conflict':
            raise ValueError('没有待处理的结局来源冲突。')
        record = next(r for r in self.ending_records if r['event'] == 'scenario_ending')
        final = self.evaluation_great[-1] if len(self.evaluation_great) == 5 else None
        all_great = all(self.evaluation_great) if len(self.evaluation_great) == 5 else None
        result = ura_rules.scenario_ending(final_great=final, all_great=all_great, rule=rule)
        if result.reward is None:
            raise ValueError('所选规则的结局仍未知。')
        self._apply_ending_reward(record, result.reward)
        record['rule'] = rule
        self.ending_rule = rule
        self.pending_events.pop(0)
        self.log.append(f'结局规则由玩家或自动策略选择：{rule}；来源冲突未判定。')
        if self.turn == 78 and not self.pending_events:
            self.final_shop = True

    def _prepare_pre_action_event(self):
        # An old frame without an arrival marker must not replay the opener.
        previous = getattr(self, '_pre_action_event_turn', self.turn)
        self._pre_action_event_turn = self.turn
        if previous >= self.turn or self.pending_events or not self.friend_event or self.friend_unlocked:
            return
        present, slot = self._tucker_card_status()
        if present:
            # JP Team per-turn opener, measured by bond band after first meeting.
            chance = 0.68 if self.bonds[slot] >= 60 else 0.15
            if self.rng.random() < chance:
                self._queue_tucker_event('unlock')

    def _guest_capacity(self):
        # 练习参与者上限17：全部支援卡（含友人）和嘉宾；预览另限嘉宾11人。
        return max(0, min(11 - len(self.guest_types), 17 - len(self.cards) - len(self.guest_types)))

    def _resolve_guest_arrival(self, phase):
        arrived = self.rng.random() < self.guest_arrival_probability
        count = min(3, self._guest_capacity()) if arrived else 0
        types = [self.rng.randrange(5) for _ in range(count)]
        self.guest_types.extend(types)
        self.event_outcomes.append(dict(event=f'第{phase}次评价后嘉宾', status='simulated_probability_unknown',
                                        selected=dict(arrived=arrived, types=types), selected_by='automatic',
                                        probability=None, simulated_probability=self.guest_arrival_probability,
                                        source=events.guest_arrival(phase)['source']))
        self.log.append(f'第{phase}次评价后嘉宾自动判定：抽中={arrived}，加入{count}人；'
                        f'概率{self.guest_arrival_probability:g}为练习假设，非官方值；类型均匀抽样为近似。')

    def _complete_turn(self):
        if not self.turn_in_progress or self.pending_events:
            raise RuntimeError('回合事件尚未处理。')
        if self.turn in self.evaluation_settled_turns:
            raise RuntimeError('评价会已结算，禁止重复发放。')
        self.turn_in_progress = False
        tw_island.close_turn(self)
        if self.turn == 78:
            # Capture the pre-settlement marker: _settle_ending may set it during
            # this very turn. A missing or malformed marker is not proof of a
            # fresh episode, even when new reporter provenance is present.
            legacy_ending = (getattr(self, 'ending_processed', None) is not False or
                             any(not isinstance(r, dict) or r.get('event') == 'scenario_ending'
                                 for r in self.ending_records))
            final_race = next((r for r in self.race_results if r['turn'] == 78), None)
            if legacy_ending:
                pass
            elif final_race and final_race.get('ura_prior_qualification') == 'known_pass':
                self._settle_ending()
            else:
                self.ending_records.append(dict(event='scenario_ending', status='unknown', applied=False,
                    candidates=[asdict(ura_rules.ENDING_HIGH), asdict(ura_rules.ENDING_LOW)],
                    sources=[ura_rules.ISLAND_SOURCE, ura_rules.ALL_EVALUATIONS_SOURCE],
                    note='URA前序资格记录不足，不能假定出线或发放结局。'))
                self.log.append('URA前序资格未知；无人岛结局未结算。')
            self._settle_tucker_ending(episode_eligible=(
                True if not legacy_ending and final_race and final_race.get('ura_prior_qualification') == 'known_pass'
                and final_race.get('rank') == 1
                and final_race.get('ura_qualification') == 'qualified' else None))
            if (not legacy_ending and final_race and final_race.get('rank') == 1
                    and final_race.get('ura_qualification') == 'qualified'
                    and final_race.get('ura_prior_qualification') == 'known_pass'):
                self.final_shop = True
                tw_events.schedule_trainee(self, 'ending')
                while self.pending_events and self._classified_pending()['automatic']:
                    self.resolve_automatic_event()
            self._settle_reporter_ending(prior_ending=legacy_ending)
            self.final_shop = not self.pending_events
            if not legacy_ending:
                self.log.append('URA决赛已记录；结局按社区参考自动处理，未知部分保留。')
            return
        if self.turn == 72:
            self.log.append(f'进入URA：剩余岛训券{self.ura_expired_tickets}张失效；URA随机事件概率未知，沿参考模型暂不模拟。')
        self.turn += 1
        tw_island.open_turn(self)
        tw_events.calendar(self, 'arrival')
        if self.turn == 73:
            tw_events.calendar(self, 'complete')
        self._settle_chrono_watch()
        if self.turn in (31,55):
            self.inherit()
        if self._chrono_events_enabled() and self.turn in events.FIXED:
            if self.turn in (51,55):
                festival = events.fixed(self.turn)
                if not self._festival_recorded(festival, self.turn):
                    self._queue_or_apply_festival(festival, self.turn)
            else:
                self.pending_events.append(events.fixed(self.turn))
        if self.turn == 25:
            self._queue_tucker_classic_new_year()

        config = self._config()
        user_christmas = config is not None and config.episode_behavior in CHRISTMAS_USER_RULE_BEHAVIORS
        if user_christmas and self.turn == CHRISTMAS_USER_RULE['turn']:
            self._settle_current_christmas(events.christmas())
        elif not user_christmas and self.turn == 71 and self._chrono_events_enabled():
            festival = events.christmas()
            if not self._festival_recorded(festival, self.turn):
                self.christmas_turn = 71
                self._queue_or_apply_festival(festival, self.turn)
        self._prepare_pre_action_event()
        if not self.pending_events:
            self.roll_positions()

    def _npc_click(self, train):
        for name, at in getattr(self, "npc", {}).items():
            if at != train:
                continue
            if name == 'reporter':
                self._reporter_check()
                bond = self.npc_bond.get(name) if isinstance(self.npc_bond, dict) else None
                if type(bond) is not int or not 0 <= bond <= 100:
                    continue  # Missing reporter is unknown, never zero.
            else:
                bond = self.npc_bond.get(name, 0)
            extra = 2 if bond < 40 else 3 if bond < 60 else 4 if bond < 80 else 5
            if name == "yayoi":
                self.skill_pt += extra
            else:
                self.add_stats([extra if i == train else 0 for i in range(5)])
            self.npc_bond[name] = min(100, bond+7)
            if name == 'reporter':
                ledger = getattr(self, '_reporter_provenance', None)
                if isinstance(ledger, dict) and ledger.get('complete') is True:
                    ledger['changes'].append(dict(turn=self.turn, before=bond,
                        after=self.npc_bond[name], source='practice_training_plus_7'))
                    ledger['value'] = self.npc_bond[name]

    def attribute_score(self):
        return attribute_score(self.stats, SCORE_TABLE)

    def score_breakdown(self):
        # Pass dependencies from the compatibility entry point. Test injections
        # and older content providers still use the engine-level names.
        unique_name = self._unique_name()
        skills = self.skills
        if unique_name != 'Weaving History':
            # Adapt the generic stars/level formula to the old scorer's fixed
            # unique slot. This never grants Chrono's skill in the episode.
            skills = [name for name in self.skills if name not in (unique_name, 'Weaving History')]
            if unique_name in self.skills:
                skills.append('Weaving History')
        result = scoring.score_breakdown(
            skills, self.aptitudes, getattr(self, 'evolution_history', None),
            getattr(self, 'inherited_learned', set()), getattr(self, 'inherited_hints', None),
            getattr(self, 'inherited_hint_conflicts', None),
            unique_stars=self.unique_stars, unique_initial_level=self.unique_initial_level,
            unique_level_delta=self.unique_level_delta, attribute_score=self.attribute_score, internal_stats=self.stats,
            skill_id=skill_id, skill_ancestors=skill_ancestors, score_skills=score_skills,
            unique_skill_score=unique_skill_score, inherited_fixed_score=inherited_fixed_score,
            evolution_index=evolution_facts._index, rules=RULES, bwiki_rows=BWIKI_ROWS,
            scenario_identities=_G15_IDENTITIES, inherited_fixed=INHERITED_FIXED, skill_registry=SKILL_REGISTRY)
        result['unique']['name'] = unique_name
        return result

    def score(self):
        # 仅已知部分；未知技能可能隐藏重复链，不能宣称是官方完整分数或下界。
        return self.score_breakdown()['known_total']

    def view(self):
        self._require_card_instances()
        # Perform view work on a separate game and detach even module-level constants.
        evolution = self.evolution_view()
        result = copy.deepcopy(copy.deepcopy(self)._view_snapshot())
        result['evolution'] = evolution
        result['awakening_practice'] = self.awakening_practice_view()
        return result

    def _view_snapshot(self):
        legal = self.legal_actions()
        caps = list(self._runtime_value('CAPS', CAPS))
        positions_available = not self.pending_events
        previews = []
        if not self.done and positions_available:
            for i,p in enumerate(self.previews(cache=False)):
                final = [min(internal(cap),s+n) for cap,s,n in zip(caps,self.stats,p['trainValue'])]
                gains = [displayed(x)-displayed(s) for s,x in zip(self.stats,final)]
                previews.append(dict(action=i,gains=gains,skill=p['trainValue'][5],hp=p['trainVitalChange'],
                                     fail=p['failRate'],pioneer=p['mj_trainPioneerPt'],
                                     hint_names=[c['name'] for j,c in enumerate(self.cards) if self.positions[j]==i and self.hint_marks[j]]))
                if 'laziness' in p:
                    previews[-1]['laziness'] = p['laziness']
        island = self.island_preview()
        if island:
            island = dict(gains=[displayed(min(internal(c),s+n))-displayed(s) for c,s,n in zip(caps,self.stats,island['mj_islandValue'])],
                          skill=island['mj_islandValue'][5],pioneer=island['mj_islandPioneerPt'],
                          **({'laziness': island['laziness']} if 'laziness' in island else {}))
        breakdown = self.score_breakdown()
        return dict(seed=self.seed,affinity=self.affinity,turn=self.turn,hp=self.hp,max_hp=self.max_hp,
                    mood=self.mood,stats=self.display_stats,caps=caps,skill_pt=self.skill_pt,
                    initial_skill_pt_reward=copy.deepcopy(getattr(self, 'initial_skill_pt_reward', None)),
                    attribute_score=breakdown['attribute'],skill_score=None,
                    known_skill_score=breakdown['known_skill'],score_breakdown=breakdown,
                    aptitudes=self.aptitudes,skills=self.skills,hints=self.hints,shop=self.skill_shop(),goal=self.goal,next_goal=self.next_goal,
                    camp=self.camp,camp_training=self.camp_training,ura_stage=self.ura_stage,
                    ura_expired_tickets=self.ura_expired_tickets,race_results=copy.deepcopy(self.race_results),
                    fans_estimate=self.fans_estimate,fans_complete=self.fans_complete,
                    fans_note=(f"初始{self._runtime_value('initial', {'fans': 1})['fans']}人；"
                               '1.05395有限样本估计与向下取整，非真实粉丝或精确期望。'),
                    fans_initial_source='https://wikiwiki.jp/vip_umamusume/育成全般',
                    ending_records=copy.deepcopy(self.ending_records),race_conflict_source=self.race_conflict_source,ending_rule=self.ending_rule,
                    legal=legal,done=self.done,failed=self.failed,score=self.score(),passed=self.passed,
                    goal_results=copy.deepcopy(self.goal_results),all_goal_results_passed=self.all_goal_results_passed,
                    race_simulation=(self.race_simulation_view(self.practice_race_session['game_id'])
                                     if getattr(self, 'practice_race_session', None) is not None else None),
                    race_simulation_note='双人未校准假设；非真实全场名次或胜率。角色现有技能未自动模拟，仅使用明确输入的假设技能。',
                    race_rules_note='育成赛按实际模拟名次和目标门槛结算。',
                    final_shop=self.final_shop,turn_in_progress=self.turn_in_progress,
                    positions_available=positions_available,
                    previews=previews,island=island,pioneer=self.pioneer,ticket=self.ticket,
                    facilities=self.facilities,branches=self.branches,planning=self.planning,
                    plan_space=self.plan_space,plan_used=self.plan_used,plan=self.plan,
                    choices=self.facility_choices(),evaluations=self.evaluations,
                    event=self._event_view(),
                    event_outcomes=copy.deepcopy(self.event_outcomes),
                    friend_unlocked=self.friend_unlocked,outing_stage=self.outing_stage,
                    guests=[dict(type=t,position=(self.guest_positions[i] if positions_available and i < len(self.guest_positions) else None))
                            for i,t in enumerate(self.guest_types)],
                    conditions=sorted(self.conditions),
                    unique_level_delta=self.unique_level_delta,
                    card_event_stages=self.card_event_stages.copy(),
                    # Existing UI treats null position as a name; hide cards until stable.
                    cards=([dict(**c,bond_now=self.bonds[i],position=self.positions[i],shiny=self.shiny(i),hint_mark=self.hint_marks[i]) for i,c in enumerate(self.cards)] if positions_available else []),
                    inheritance=self.inheritance_log,log=self.log[-80:],
                    notes=detached(self._runtime_value('NOTES', NOTES)),
                    legacies=detached(self._runtime_value('LEGACIES', LEGACIES)))


def simple_action(game):
    legal = game.legal_actions()
    if legal == [7]:
        return 7
    if game.hp < 35:
        return 5 if 5 in legal else 6
    return 0 if game.display_stats[0] <= game.display_stats[1] else 1


def automatic_step(game, policy, model, rng, considered, event_policy, decision_info=None):
    """推进一个明确记录的自动决策；返回可训练轨迹，未知结果仅是练习策略。"""
    if model is not None:
        # Only a class-declared opt-in counts, including inherited methods.
        validator = getattr(type(model), 'validate_practice_content', None)
        if callable(validator):
            validator(model, game)
    game._require_no_race_pending()
    if game.done:
        return None
    if game.pending_events:
        # Include classification and policy selection in the event transaction.
        game_rng = game.rng
        state = copy.deepcopy({k: v for k, v in game.__dict__.items() if k != 'rng'})
        game_rng_state = game_rng.getstate()
        policy_rng_state = rng.getstate()
        considered_state = copy.deepcopy(considered)
        decision_state = copy.deepcopy(decision_info) if decision_info is not None else None
        try:
            current = game._classified_pending()
            if current.get('automatic'):
                if decision_info is not None:
                    decision_info.update(decision_source='automatic_event', proposal=None, executed=None)
                game.resolve_automatic_event()
                return None
            if decision_info is not None:
                decision_info.update(decision_source=('model_event' if event_policy == 'network' and model is not None else
                                                      event_policy if event_policy in ('first', 'uniform') else 'deterministic'),
                                     proposal=None, executed=None)
            if event_policy == 'network' and model is not None:
                index,record=model.choose_event(game,rng)
            elif event_policy in ('first','uniform'):
                bound = game._config()
                story_uniform = (event_policy == 'uniform' and bound is not None and
                                 bound.identity['preset_id'] in ('chrono-stories-practice-v1',
                                                                 'island-rules-practice-v1', 'island-unified-all-enabled-v1'))
                choices = current['choices'] if story_uniform else game.pending_events[0]['choices']
                index=0 if event_policy=='first' else rng.randrange(len(choices))
                record=None
            else:
                raise ValueError('事件选择未指定，不能自动跳过。')
            if decision_info is not None:
                if ((event_policy == 'network' and isinstance(model, StoryTinyPolicy)) or
                        (event_policy == 'uniform' and story_uniform)):
                    # The story policy observes verified classified choices.  Legacy
                    # card queue rows can instead be individual random outcomes.
                    # Fail closed if the callback changed the verified head.
                    if game._classified_pending() != current:
                        raise ValueError('事件选项在策略选择后发生变化，保持待处理。')
                    choice = current['choices'][index]
                else:
                    choice = game.pending_events[0]['choices'][index]
                decision_info.update(proposal={'index': index, 'label': choice['label']},
                                     executed={'index': index, 'label': choice['label']})
            game.log.append(f'自动事件决策：{event_policy} · 选项{index+1}')
            game.choose_event(index, selected_by=event_policy)
            return record
        except Exception:
            game.__dict__.clear()
            game.__dict__.update(state)
            game.rng = game_rng
            game_rng.setstate(game_rng_state)
            rng.setstate(policy_rng_state)
            considered.clear()
            considered.update(considered_state)
            if decision_info is not None:
                decision_info.clear()
                decision_info.update(decision_state)
            raise
    unresolved = next((r for r in game.race_results if r.get('reward_status') == 'conflict'), None)
    if unresolved is not None:
        if decision_info is not None:
            decision_info.update(decision_source='source_policy', proposal=None,
                                 executed={'turn': unresolved['turn'], 'source': 'gamewith'})
        game.resolve_race_conflict(unresolved['turn'], 'gamewith', selected_by='automatic_policy')
        return None
    if game.planning:
        if decision_info is not None:
            decision_info.update(decision_source='facility_recommend', proposal=None, executed={'action': 'recommend'})
        game.recommend()
        return None
    candidates=[s for s in game.skill_shop() if s['name'] not in considered and not s['learned']
                and s['cost'] is not None and s['prerequisite_met'] and s['cost']<=game.skill_pt]
    if candidates:
        item=candidates[0];considered.add(item['name'])
        if decision_info is not None:
            decision_info.update(decision_source=('uniform' if model is None or getattr(model, 'trace_random_policy', False) else 'model_skill'), proposal=None, executed=None)
        if model is not None:
            decision,record=model.choose_skill(game,item,rng)
        else:
            decision,record=rng.randrange(2),None
        if decision_info is not None:
            decision_info.update(proposal={'skill': item['name'], 'buy': bool(decision)},
                                 executed={'skill': item['name'], 'buy': bool(decision)})
        game.log.append(f"自动技能决策：{item['name']} · "+('购买' if decision else '暂不购买'))
        if decision: game.buy_skill(item['name'])
        return record
    if game.final_shop:
        if decision_info is not None:
            decision_info.update(decision_source='deterministic', proposal=None, executed={'action': 'finish'})
        game.log.append('自动终局决策：没有未处理的可购买技能，结束。')
        game.finish_episode()
        return None
    if game.done:
        return None
    if decision_info is not None:
        decision_info.update(decision_source=('deterministic' if policy == 'simple' else
                             'uniform' if model is None or getattr(model, 'trace_random_policy', False) else 'model_action'),
                             proposal=None, executed=None)
    if policy=='simple':
        action=simple_action(game);record=None
        if getattr(game, 'content_identity', {}).get('preset_id') == 'island-unified-all-enabled-v1':
            from practice_room.policies.unified import medical_target
            if medical_target(game) is not None:
                action = 10
    elif model is not None:
        action,record=model.choose(game,rng)
    else:
        legal=game.legal_actions()
        if (6 in legal and not game.camp_training and game.friend_unlocked and game.outing_stage < 5
                and game._tucker_actions_enabled()):
            legal = legal + [9]
        if getattr(game, 'content_identity', {}).get('preset_id') == 'island-unified-all-enabled-v1':
            from practice_room.policies.unified import medical_target
            if medical_target(game) is not None:
                legal = list(legal) + [10]
        action=rng.choice(legal);record=None
    if decision_info is not None:
        decision_info['proposal'] = {'action': action}
    chosen_race_id = None
    if action == 7 and not game.goal and not game.ura_stage:
        fans = game.fans_estimate if game.fans_complete else None
        eligible = sorted((r for r in optional_races.races_at(game.turn)
                           if r.first_fans_base is not None and
                           optional_races.fan_requirement_met(game.turn, r.race_id, fans) is True),
                          key=lambda r: r.race_id)
        if eligible:
            chosen_race_id = eligible[0].race_id
            game.log.append(f'自动可选赛：按已收录且粉丝门槛满足、ID字典序选择{chosen_race_id}；其他资格未知。')
        else:
            legal = game.legal_actions()
            alternatives = [a for a in legal if a in range(7)]
            if not alternatives:
                raise ValueError('无已核可选赛事及其他合法动作。')
            action = 5 if game.hp < 35 and 5 in alternatives else alternatives[0]
            record = None  # 未执行的网络动作7不得进入训练轨迹。
            if decision_info is not None:
                decision_info['proposal_source'] = decision_info['decision_source']
                decision_info['decision_source'] = 'fallback'
            game.log.append('自动可选赛回退：无已收录且粉丝门槛满足的赛事，改选合法动作；不记录原网络轨迹。')
    if decision_info is not None:
        decision_info['executed'] = {'action': action, 'race_id': chosen_race_id}
    game.log.append('自动回合决策：'+('医疗' if action==10 else '塔可外出' if action==9 else ACTIONS[action]))
    if action == 10:
        from practice_room.policies.unified import medical_target
        game.clinic_visit(medical_target(game))
    elif action==9: game.friend_outing()
    else: game.step(action, race_id=chosen_race_id)
    return record

def _trace_race_summary(record):
    """只复制已发生赛事及其实际候选，不复制未选择的赛事目录。"""
    fields = ('turn','stage','key','race_id','name','participated','rank','rank_source',
              'reward_status','fan_qualification','other_eligibility','ura_qualification',
              'ura_prior_qualification','fans_estimate_after','fans_complete_after',
              'fans','reward','reward_candidate','fans_candidate','source_candidates')
    return {key: copy.deepcopy(record[key]) for key in fields if key in record}


def trace_snapshot(game):
    """紧凑只读快照：属性含显示值及内部值，粉丝为有完整性标记的估计。"""
    return dict(turn=game.turn, ura_stage=game.ura_stage, camp_training=game.camp_training,
                stats=game.display_stats.copy(), stats_internal=game.stats.copy(),
                hp=game.hp, max_hp=game.max_hp, mood=game.mood, skill_pt=game.skill_pt,
                fans_estimate=game.fans_estimate, fans_complete=game.fans_complete,
                facilities=game.facilities.copy(), branches=game.branches.copy(),
                bonds=game.bonds.copy(), npc_bond=copy.deepcopy(game.npc_bond),
                conditions=sorted(game.conditions), skills=game.skills.copy(),
                hints=copy.deepcopy(game.hints), aptitudes=copy.deepcopy(game.aptitudes),
                unique=copy.deepcopy(game.score_breakdown()['unique']),
                race_results=[_trace_race_summary(r) for r in game.race_results], goal_results=copy.deepcopy(game.goal_results),
                ending_records=copy.deepcopy(game.ending_records),
                event_outcomes=copy.deepcopy(game.event_outcomes),
                pending_events=copy.deepcopy(game.pending_events),
                pioneer=game.pioneer, ticket=game.ticket,
                plan=copy.deepcopy(game.plan), plan_space=game.plan_space, plan_used=game.plan_used,
                friend_unlocked=game.friend_unlocked, outing_stage=game.outing_stage,
                done=game.done, failed=game.failed, planning=game.planning,
                final_shop=game.final_shop, turn_in_progress=game.turn_in_progress,
                pending_event=game._classified_pending()['title'] if game.pending_events else None)


def trace_result(game):
    """最终摘要独立拷贝，不将社区估计或未知变为实测。"""
    return dict(score=game.score(), score_breakdown=copy.deepcopy(game.score_breakdown()),
                fans_estimate=game.fans_estimate, fans_complete=game.fans_complete,
                goal_results=copy.deepcopy(game.goal_results),
                all_goal_results_passed=game.all_goal_results_passed,
                race_results=copy.deepcopy(game.race_results),
                ending_records=copy.deepcopy(game.ending_records),
                final_state=trace_snapshot(game))


def _trace_kind(game):
    if game.pending_events:
        return 'event'
    if any(r.get('reward_status') == 'conflict' for r in game.race_results):
        return 'source_decision'
    if game.planning:
        return 'facility'
    return None  # 技能、终局或回合动作以本步日志识别。


def _trace_step(game, policy, model, rng, considered, event_policy, steps, collect=False):
    before = trace_snapshot(game)
    turn, stage, kind, offset = (game.turn, game.ura_stage or ('summer_camp' if game.camp else 'regular'),
                                  _trace_kind(game), len(game.log))
    decision = {'decision_source': 'deterministic', 'proposal': None, 'executed': None}
    try:
        record = automatic_step(game, policy, model, rng, considered, event_policy, decision_info=decision)
    except Exception as exc:
        logs = game.log[offset:].copy()
        try:
            after = trace_snapshot(game)
            snapshot_error = None
        except Exception as snap_exc:
            after = None
            snapshot_error = dict(type=type(snap_exc).__name__, message=str(snap_exc))
        steps.append(dict(index=len(steps)+1, turn=turn, stage=stage, kind=kind or 'error',
                          description='执行失败：'+str(exc), before=before, after=after,
                          snapshot_error=snapshot_error, logs=logs,
                          error=dict(type=type(exc).__name__, message=str(exc)),
                          included_in_trajectory=False, used_for_training=False, execution_succeeded=False, **decision))
        raise
    logs = game.log[offset:].copy()
    if kind is None:
        if any(x.startswith('自动技能决策：') for x in logs):
            kind = 'skill'
        elif any(x.startswith('自动终局决策：') for x in logs):
            kind = 'finish'
        else:
            kind = 'action'
    decisions = [line for line in logs if line.startswith(('自动事件决策：','事件 ',
                 '自动技能决策：','自动终局决策：','自动回合决策：','自动可选赛',
                 '第'+str(turn)+'回合计划已定：','比赛'))]
    description = '；'.join(decisions) if decisions else ('设施计划' if kind == 'facility' else kind)
    steps.append(dict(index=len(steps)+1, turn=turn, stage=stage, kind=kind,
                      description=description, before=before, after=trace_snapshot(game), logs=logs,
                      included_in_trajectory=bool(collect and record is not None), used_for_training=False,
                      execution_succeeded=True, **decision))
    return record


def run_episode(seed=1, policy='random', affinity=0, model=None, policy_rng=None, collect=False,
                event_policy=None, trace_steps=None, trace_context=None, *,
                content: ContentBundle | None = None, preset_id: str | None = None):
    """trace_steps 可选接收完整只读记录；返回值和REINFORCE轨迹不变。"""
    game = Practice(seed, affinity, content=content, preset_id=preset_id)
    rng = policy_rng or random.Random(seed+100000)
    if trace_context is not None:
        trace_context['initial_logs'] = game.log.copy()
    trajectory,considered = [],set()
    try:
        while not game.done:
            if trace_steps is None:
                record=automatic_step(game,policy,model,rng,considered,event_policy)
            else:
                record=_trace_step(game,policy,model,rng,considered,event_policy,trace_steps,collect)
            if collect and record is not None: trajectory.append(record)
    except Exception:
        if trace_context is not None:
            try:
                trace_context['result'] = trace_result(game)
            except Exception:
                trace_context['result'] = None
        raise
    return game,trajectory
