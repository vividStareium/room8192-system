"""Offline event decisions on the frozen six-card turn policy and V1 settlements."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from practice_room.content.user_island import DEFAULT_DECK, USER_PRESET
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR

from . import features, policy, runner
from .runner import fork_game, new_game


TURN_MODEL_SHA256 = 'a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5'
TURN_MODEL_PATH = Path(__file__).resolve().parents[2] / 'models' / 'island-six-v1.json'
_DECK = sorted(DEFAULT_DECK)


def _require_six_card_episode(game):
    config = game._config()
    if (config is None or config.episode_behavior != CURRENT_EPISODE_BEHAVIOR
            or config.identity['preset_id'] != USER_PRESET
            or sorted((r['card_id'], r['level']) for r in game.card_instances) != _DECK):
        raise ValueError('事件 runner 需要本轮六卡与当前回合规则')


@lru_cache(maxsize=1)
def _turn_model():
    if sha256(TURN_MODEL_PATH.read_bytes()).hexdigest() != TURN_MODEL_SHA256:
        raise ValueError('六卡回合模型与冻结的 V1 权重不符')
    model = policy.load_model(TURN_MODEL_PATH)
    if sha256(TURN_MODEL_PATH.read_bytes()).hexdigest() != TURN_MODEL_SHA256:
        raise ValueError('六卡 V1 回合模型在加载时发生变化')
    return model


def frozen_turn_action(game):
    """The same top prediction used in the original V1 evaluation."""
    _require_six_card_episode(game)
    ranked = policy.predict(_turn_model(), features.encode(game))
    if not ranked:
        raise ValueError('当前局面没有回合决策')
    return ranked[0]['id']


def event_indices(game):
    """Real zero-based indices of the current player decision, excluding singletons."""
    if game.done or not game.pending_events or game._race_pending():
        return ()
    event = game._event_view()
    if event['automatic'] or len(event['choices']) < 2:
        return ()
    return tuple(range(len(event['choices'])))


def apply_event(game, index, *, selected_by=None):
    """Resolve this choice through the engine; subsequent queued work stays pending."""
    _require_six_card_episode(game)
    _apply_event(game, index, selected_by=selected_by)


def _apply_event(game, index, *, selected_by=None):
    """Settle after the calling policy has checked its episode domain."""
    if type(index) is not int or index not in event_indices(game):
        raise ValueError(f'当前事件没有可选的第 {index!r} 项（0 基）')
    if selected_by is None:
        selected_by = 'first' if index == 0 else 'advisor'
    if type(selected_by) is not str or not selected_by:
        raise ValueError('事件选择来源无效')
    game.choose_event(index, selected_by=selected_by)


def _count(counts, kind):
    if counts is not None:
        counts[kind] = counts.get(kind, 0) + 1


def advance_to_event(game, *, counts=None):
    """Advance to a manual multi-choice queue head (True) or terminal state (False).

    Counts, if supplied, accumulate automatic/single resolutions, turn actions
    and multi-choice stops. Calling again at the same stop counts another stop.
    """
    _require_six_card_episode(game)
    while not game.done:
        game._require_no_race_pending()
        if game.pending_events:
            current = game._classified_pending()
            if current['automatic']:
                game.resolve_automatic_event()
                _count(counts, 'automatic')
            elif len(current['choices']) == 1:
                game.choose_event(0, selected_by='first')
                _count(counts, 'single')
            elif len(current['choices']) >= 2:
                _count(counts, 'multi')
                return True
            else:
                raise ValueError('手选事件缺少选项，保留待处理状态')
        elif (conflict := runner._conflict(game)) is not None:
            game.resolve_race_conflict(conflict['turn'], 'gamewith', selected_by='automatic_policy')
        elif game.planning:
            game.recommend()
        elif game.final_shop:
            runner._buy_final_skills(game)
            game.finish_episode()
        else:
            runner.apply_action(game, frozen_turn_action(game))
            _count(counts, 'turn')
    return False


def play_events(game, choose=None, *, counts=None):
    """Finish from any offline checkpoint; choose(game) returns the actual choice index."""
    while advance_to_event(game, counts=counts):
        index = 0 if choose is None else choose(game)
        apply_event(game, index)
    return game.score()
