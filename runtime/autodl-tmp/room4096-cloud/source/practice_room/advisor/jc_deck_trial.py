"""Offline eleven-card pool Japan Cup experiment. No live room, journal or six-card adviser."""
from itertools import combinations
from functools import lru_cache
import json
from pathlib import Path

from engine import Practice
from practice_room.content.user_island import DEFAULT_DECK, USER_PRESET, user_deck_pool, user_island_content
from practice_room.core.runtime import resolve_runtime
from practice_room.japan_cup import timing
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR, require_rules

from . import runner
from .rules import _ticket_value
from .skill_budget import skill_advice


REPORT = Path(__file__).resolve().parents[2] / 'models' / 'island-jc-deck-trial.json'
POLICY = '独立共享东京草2400前列规则 v1（面板训练、首项事件、推荐建设、终局技能预算）'
LOCKED_CARD = ('tucker-bryne-instinct', 50)
SCHEMA = 'jc-deck-pool-trial/tucker-v3'
NATIVE_SHA = '4e96ded55654dbaf3dc35c6f7e2978b98388ce859fe1a46822729e0cfc65af70'


@lru_cache(maxsize=1)
def candidates():
    pool = user_deck_pool()
    available = []
    owners = set()
    for card in pool['cards']:
        level, = card['levels']
        available.append((card['card_id'], level))
        owners.add(card['character_id'])
    if len(owners) != 11 or len(available) != 11:
        raise ValueError('本次比较仅覆盖当前11名不同角色各一张卡的目录')
    decks = []
    if LOCKED_CARD not in available:
        raise ValueError('练习卡池缺少塔克 Lv50')
    for others in combinations(sorted(set(available)-{LOCKED_CARD}), 5):
        selected = (LOCKED_CARD, *others)
        # Preserve every retained card's original slot. Fill empty slots by stable card ID.
        additions = iter(card for card in selected if card not in DEFAULT_DECK)
        decks.append(tuple(card if card in selected else next(additions) for card in DEFAULT_DECK))
    return tuple(sorted(decks, key=lambda deck: (len(set(deck)-set(DEFAULT_DECK)), deck)))


@lru_cache(maxsize=64)
def _bundle(deck):
    if not any(set(deck) == set(candidate) for candidate in candidates()):
        raise ValueError('配卡策略要求锁定塔克 Lv50，并从其余10张中选择5张')
    return user_island_content([dict(card_id=cid, level=level) for cid, level in deck])


@lru_cache(maxsize=64)
def _canonical(deck):
    return resolve_runtime(_bundle(deck), USER_PRESET, episode_behavior=CURRENT_EPISODE_BEHAVIOR)


def require_trial_domain(game):
    if type(game) is not Practice:
        raise ValueError('配卡实验需要真实的本地 Practice 对象')
    rows = game.card_instances  # Also validates mutable cards against every bound slot/effect.
    deck = tuple((row['card_id'], row['level']) for row in rows)
    config = game._config()
    if (config is None or config.episode_behavior != CURRENT_EPISODE_BEHAVIOR
            or config.identity.get('character_id') != 'chrono-genesis'
            or config.identity.get('preset_id') != USER_PRESET
            or config != _canonical(deck) or game.content_identity != config.identity):
        raise ValueError('练习角色、规则或目录绑定不一致')
    require_rules(game)
    return deck


def turn_choice(game):
    if LOCKED_CARD not in tuple((r['card_id'],r['level']) for r in game.card_instances):
        raise ValueError('当前配卡策略需要塔克 Lv50')
    actions = runner.legal_actions(game)
    if len(actions) == 1:
        return actions[0]
    # Only normal training panels are observed. Island preview would sample future RNG.
    panels = game.previews(cache=False)
    stats = game.display_stats
    weights = (2.35 if stats[0] < 1650 else 1.15,
               2.25 if stats[1] < 950 else 0.65,
               1.46 if stats[2] < 1150 else 0.84,
               0.95 if stats[3] < 900 else 0.55,
               1.30 if stats[4] < 1050 else 0.72)
    caps = game._config().values['CAPS']
    missing = game.max_hp - game.hp
    hp_weight = (1.02 if game.hp < 55 else 0.63) * (0.45 if game.turn > 74 else 1)
    mood = (5-game.mood) * 6
    scores = {5: hp_weight * min(51, missing) - 8,
              6: hp_weight * min(40 if game.camp_training else 10, missing) + mood - 6,
              7: 8, 9: 23 + hp_weight * min(40, missing) + mood,
              10: hp_weight * min(20, missing) + min(32, 3*(78-game.turn))}
    if 8 in actions:
        scores[8] = _ticket_value(game, panels)
    for i, panel in enumerate(panels):
        gain = panel['trainValue']
        value = sum(w * min(max(0, cap-old), delta) for w, cap, old, delta
                    in zip(weights, caps, game.stats, gain[:5], strict=True))
        members = [j for j, position in enumerate(game.positions) if position == i]
        bond = sum(9*(game.bonds[j]<80) + 5*(game.cards[j]['type']==5 and not game.friend_unlocked)
                   for j in members) * max(0, 1-game.turn/65)
        reward = (value + bond + 0.68*gain[5] + hp_weight*min(missing,panel['trainVitalChange'])
                  + 4*sum(game.hint_marks[j] for j in members)
                  + (0.12 if not game.built_full else 0.02)*panel['mj_trainPioneerPt'])
        failure = panel['failRate']/100
        refusal = panel.get('laziness', {}).get('refusal_probability', 0)
        scores[i] = (1-refusal)*((1-failure)*reward - failure*30)
    return max(actions, key=scores.__getitem__)


def grow(deck, seed, *, timed_shop=False):
    if type(seed) is not int or not 101000 <= seed <= 103999:
        raise ValueError('配卡种子范围为101000–103999')
    game = Practice(seed=seed, content=_bundle(deck), preset_id=USER_PRESET,
                    episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    require_trial_domain(game)
    while not game.done:
        game._require_no_race_pending()
        if game.pending_events:
            if game._classified_pending()['automatic']:
                game.resolve_automatic_event()
            else:
                game.choose_event(0, selected_by='first')
        elif (conflict := runner._conflict(game)) is not None:
            game.resolve_race_conflict(conflict['turn'], 'gamewith', selected_by='automatic_policy')
        elif game.planning:
            game.recommend()
        elif game.final_shop:
            if timed_shop:
                from .jc_shop import neutral_shop_advice
                plan = neutral_shop_advice(game)
                game.deck_trial_portfolios = [
                    {k: item[k] for k in ('label','aliases','mean_raw_seconds','native_input_sha256','sample_count')}
                    for item in plan['candidates']]
            else:
                plan = skill_advice(game)
            if plan['status'] != 'ready':
                raise ValueError('终局预算不可执行')
            for step in plan['steps']:
                game.buy_skill(step['name'])
            game.finish_episode()
        else:
            runner.apply_action(game, turn_choice(game))
    if not timing._settled(game):
        raise ValueError('本次育成未产生成品，不得忽略失败局')
    return game


def evaluate_pool_finished(game):
    """UI/experiment adapter. The race scorer owner validates the public backend domain."""
    return timing.evaluate_finished(game)


def trial_summary():
    """Read-only prefill contract. Never start a search or a live episode from the UI."""
    unavailable = dict(status='unavailable', reason='现有卡池配卡试验尚无完整留出结果',
                       policy=POLICY, metric='mean_raw_seconds', races_per_horse=36,
                       screen_n=0, validation_n=0, recommendation='inconclusive',
                       outgoing=None, incoming=None, deck=[], outgoing_cards=[], incoming_cards=[],
                       reference_mean_seconds=None, candidate_mean_seconds=None,
                       delta_seconds=None, ci95_seconds=None, limitations=[], top3=[],
                       measured_combinations=0, universe_size=252, schema=SCHEMA,
                       locked_card=dict(card_id=LOCKED_CARD[0],level=LOCKED_CARD[1]))
    try:
        report = json.loads(REPORT.read_bytes())
        if report['schema'] != SCHEMA or report['status'] != 'complete':
            return unavailable
        summary = report['summary']
        prefills = [summary[k] for k in ('deck','recommended_deck','reference_deck')]
        prefills.extend(item['deck'] for item in summary['top3'])
        for rows in prefills:
            deck = tuple((row['card_id'],row['level']) for row in rows)
            if any(type(level) is not int for _,level in deck) or deck not in candidates():
                raise ValueError('报告含不合格的塔克预填牌组')
        if (summary['schema'] != SCHEMA or summary['locked_card'] != unavailable['locked_card']
                or summary['universe_size'] != len(candidates()) or summary['status'] != 'ready'
                or summary['validation_n'] != 16 or summary['metric'] != 'mean_raw_seconds'
                or report['native_sha256'] != NATIVE_SHA):
            raise ValueError('报告与本轮评测不匹配')
        return {**unavailable, **summary}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(unavailable, reason=f'配卡试验报告不可用：{exc}')


def pool_advice(game):
    """Read-only manual-room suggestion for the independently tested policy."""
    timing.require_timing_domain(game)
    if LOCKED_CARD not in tuple((r['card_id'],r['level']) for r in game.card_instances):
        return dict(status='unavailable',reason='配卡试验的共用养法要求编入塔克 Lv50')
    require_trial_domain(game)
    if game.done or game.failed or game._race_pending():
        return dict(status='unavailable',reason='当前状态没有可执行的公共配卡建议')
    if game.pending_events:
        event = game._event_view()
        if event['automatic']:
            return dict(status='ready',kind='automatic_event')
        return dict(status='ready',kind='event',choice=0)
    if (conflict := runner._conflict(game)) is not None:
        return dict(status='ready',kind='race_conflict',turn=conflict['turn'],source='gamewith')
    if game.planning:
        return dict(status='ready',kind='facility',action='recommend')
    if game.final_shop:
        from .jc_shop import neutral_shop_advice
        plan = neutral_shop_advice(game)
        return dict(status=plan['status'],kind='shop_final',steps=plan['steps'],
                    selected=plan['selected'],mean_raw_seconds=plan['mean_raw_seconds'],
                    points_before=plan['points_before'],points_after=plan['points_after'],
                    candidates=[{k:p[k] for k in ('label','mean_raw_seconds','sample_count')}
                                for p in plan['candidates']])
    if game.turn_in_progress or not game.legal_actions():
        return dict(status='unavailable',reason='请先处理当前育成事项')
    return dict(status='ready',kind='turn',choice=turn_choice(game))
