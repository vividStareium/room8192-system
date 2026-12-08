"""Native preview shape for the user-selected v4 optional G1 exercise rule."""

from optional_races import race_at
from practice_room.skills.planner import strict_plan_equal


KIND = "chrono_optional_g1_choice"
RULE_ID = "user-assumed-optional-g1-top3/v1"
WIN_TITLE = "レース勝利！(1着)"
OTHER_TITLE = "G1レース後の選択"
SOURCE = "https://gamewith.jp/uma-musume/article/show/502422"
TOP3_MAX_RANK = 3
TOP3_HP, OTHER_HP, FIXED_HP = (-5, -20), (-10, -30), -15


def rule_contract():
    return dict(rule_id=RULE_ID, top3_max_rank=TOP3_MAX_RANK, top3_hp=list(TOP3_HP),
                other_hp=list(OTHER_HP), fixed_hp=FIXED_HP, draw="uniform_practice_only",
                basis="user_practice_assumption_not_tw_evidence")


def challenge_hp(rank):
    if type(rank) is not int or rank < 1:
        raise ValueError("目标外 G1 的练习结算名次未知。")
    return TOP3_HP if rank <= TOP3_MAX_RANK else OTHER_HP


def build_choice(turn, race_id, rank):
    outcomes = challenge_hp(rank)
    note = ("共同比赛奖励已入账。" if rank == 1 else "非首名的比赛奖励与粉丝仍未知。")
    note += ("下选项根据本场练习结算名次分档。分档和候选值按用户指定。组内等概率仅为本地练习假设，真实概率未知。"
             "提示是否获得及提示池未知，未发放；台服未核实。")
    return dict(
        title=WIN_TITLE if rank == 1 else OTHER_TITLE,
        kind=KIND, race_turn=turn, race_id=race_id, race_rank=rank, choice_rule=RULE_ID,
        category="比赛后事件", source=SOURCE, note=note,
        choices=[
            dict(label="うん、着実に刻まれたよ", effect=dict(hp=FIXED_HP)),
            dict(label="まだまだ、もっと積み重ねていこう！", effect={}, outcome_kind="random",
                 outcomes=[dict(label=f"体力{hp}", effect=dict(hp=hp)) for hp in outcomes]),
        ],
    )


def is_top3_preview(event):
    if type(event) is not dict:
        return False
    turn, race_id, rank = event.get("race_turn"), event.get("race_id"), event.get("race_rank")
    if (type(turn) is not int or not 1 <= turn <= 72 or type(race_id) is not str or not race_id
            or type(rank) is not int or rank < 1):
        return False
    race = race_at(turn, race_id)
    return (race is not None and race.grade == "G1"
            and strict_plan_equal(event, {**build_choice(turn, race_id, rank), "_classified": True,
                                          "classification": "player_choice", "automatic": False}))
