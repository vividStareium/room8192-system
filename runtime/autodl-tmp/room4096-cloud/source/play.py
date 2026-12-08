"""命令行练习入口。网页请运行 serve.py。"""
import sys
sys.dont_write_bytecode = True
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
from data import ACTIONS, LABELS
from engine import Practice, simple_action, automatic_step
import optional_races
from practice_room.presentation.cli_story import (
    CLI_STORY_EVENT_IDS, load_cli_story_lexicon, project_cli_story,
)
from practice_room.presentation.cli_skills import (
    load_cli_skill_lexicon, project_cli_skill_shop, project_cli_skill_evolution,
    project_cli_skill_purchase_log, project_cli_training_hint_log,
)
from practice_room.presentation.cli_records import project_cli_records
from practice_room.presentation.history import project_cli_evolution_settlement, project_log_line
from practice_room.presentation.cli_events import (
    observe_cli_current_event as observe_current_event, project_cli_current_event, current_event_processing_summary,
    current_event_net_state, current_event_net_change,
)
from practice_room.unified_config import (
    CHRISTMAS_USER_RULE, CHRISTMAS_USER_RULE_BEHAVIORS, CURRENT_EPISODE_BEHAVIOR, PRESET as UNIFIED_PRESET,
)


URA_LABELS = {
    'training_preliminary': 'URA预赛前训练', 'preliminary': 'URA预赛',
    'training_semifinal': 'URA半决赛前训练', 'semifinal': 'URA半决赛',
    'training_final': 'URA决赛前训练', 'final': 'URA决赛',
}
RANK_SOURCES = {'user_first_assumption': '用户设定的第1名假设',
                'manual': '手动提供', 'caller_reported': '调用方提供'}


def sample_fans(value):
    if not isinstance(value, dict):
        return '未知'
    estimate = value.get('sample_estimate')
    return str(estimate) if type(estimate) in (int, float) and __import__('math').isfinite(estimate) else '未知'


def format_optional_race_choice(turn, race, fans, fans_complete):
    required = race.required_fans
    known_threshold = type(required) is int and required >= 0
    gate = None
    if (known_threshold and fans_complete is True and type(fans) is int and fans >= 0
            and type(turn) is int and 1 <= turn <= 72 and type(race.turn) is int and race.turn == turn
            and type(race.race_id) is str and race.race_id.strip()):
        gate = optional_races.fan_requirement_met(turn, race.race_id, fans)
    status = '估计达标' if gate is True else '估计不足' if gate is False else '未知'
    threshold = required if known_threshold else '未知'
    return (f'  {race.race_id}: {race.name} · {race.distance_m}米 · 估计粉丝门槛 {threshold}'
            f' · 仅粉丝一项（练习）：{status}')


def print_records(view):
    projected = project_cli_records(view)
    for line in projected['lines']:
        _print_event(line)
    _print_event('记录资料详情（原始诊断）：', projected['details'])
    if view.get('turn') == CHRISTMAS_USER_RULE['turn']:
        for record in view.get('event_outcomes', ()):
            if (record.get('kind') == 'festival_decision'
                    and record.get('episode_behavior') in CHRISTMAS_USER_RULE_BEHAVIORS
                    and record.get('source') == CHRISTMAS_USER_RULE['source_id']
                    and record.get('turn') == CHRISTMAS_USER_RULE['turn']):
                _print_event('行动前 · 圣诞：' + record['note'])
                break



def resolve_conflict_command(game):
    turn = _parse_interactive_int(
        _input_event('输入有未结算冲突的比赛回合：'), '请输入有未结算冲突的比赛回合编号（整数）。')
    source = _input_event('来源 gamewith 或 game8：').strip()
    game.resolve_race_conflict(turn, source)
    _print_event('已按所选来源补结算；来源冲突未裁决。')


def _safe_text(value, stream):
    encoding = getattr(stream, 'encoding', None)
    text = str(value)
    return text.encode(encoding, errors='backslashreplace').decode(encoding) if encoding else text


def _print_event(*values, **kwargs):
    """Use the output stream's encoding without changing the stream."""
    stream = kwargs.get('file') or sys.stdout
    print(*(_safe_text(value, stream) for value in values), **kwargs)


def _input_event(prompt):
    return input(_safe_text(prompt, sys.stdout))


def _parse_interactive_int(text, error_message):
    try:
        return int(text)
    except ValueError:
        raise ValueError(error_message) from None


class _SafeArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._optionals.title = '参数说明'
        for action in self._actions:
            if action.dest == 'help':
                action.help = '显示此帮助信息并退出'
                break

    def _print_message(self, message, file=None):
        if message:
            stream = file if file is not None else sys.stderr
            stream.write(_safe_text(message, stream))

    def format_usage(self):
        usage = super().format_usage()
        prefix = 'usage: '
        if usage.startswith(prefix):
            return f'用法：{usage[len(prefix):]}'
        return usage

    def format_help(self):
        help_text = super().format_help()
        usage_prefix = 'usage: '
        if help_text.startswith(usage_prefix):
            help_text = f'用法：{help_text[len(usage_prefix):]}'
        section = '\n参数说明:\n'
        if section in help_text:
            help_text = help_text.replace(section, '\n参数说明：\n', 1)
        return help_text

    def error(self, message):
        prefix = 'unrecognized arguments: '
        if message.startswith(prefix):
            message = f'无法识别以下参数：{message[len(prefix):]}'
        self.print_usage(sys.stderr)
        self.exit(2, f'{self.prog}: 参数错误：{message}\n')

    def _get_value(self, action, arg_string):
        try:
            return super()._get_value(action, arg_string)
        except argparse.ArgumentError:
            option = action.option_strings[0] if action.option_strings else action.dest
            self.error(f"参数 {option} 的值 {arg_string!r} 类型不正确")

    def _check_value(self, action, value):
        if action.choices is not None and value not in action.choices:
            option = action.option_strings[0] if action.option_strings else action.dest
            choices = '、'.join(str(choice) for choice in action.choices)
            self.error(f"参数 {option} 的值 {value!r} 无效；可选值：{choices}")


def print_recent_log(game):
    """Display the last twelve texts without inferring saved identity or results."""
    recent = game.log[-12:]
    if not recent:
        _print_event('最近没有日志。')
        return
    for line in recent:
        projected = project_log_line(line)
        skill_log = project_cli_skill_purchase_log(line) or project_cli_training_hint_log(line)
        _print_event('日志摘要（仅文本，未验证来源及业务）：',
                     projected['display'] if skill_log is None else skill_log)
        if type(line) in (str, bytes, int, float, bool, type(None)):
            original = repr(line)
        elif type(line) in (list, dict) and projected['details']['original'] is not None:
            original = repr(projected['details']['original'])
        else:
            original = f'<非字符串日志：{type(line).__name__}；无法安全表示原文>'
        _print_event('日志原文详情：', original)


def handle_pending_event(game):
    """Return False only to stop this CLI run on an unverifiable preview.

    None retains the existing handled/input-retry path; it is not a completion
    or reward claim. A stop never submits an action or changes the game state.
    """
    observation = observe_current_event(game, include_actor_outings=True)
    event = observation['event']
    story_projection = None
    if isinstance(event, dict) and event.get('event_id') in CLI_STORY_EVENT_IDS:
        story_projection = project_cli_story(event, load_cli_story_lexicon())
    display = project_cli_current_event(observation, story_projection=story_projection)
    _print_event(display['title'])
    _print_event('名称与结果候选仅为只读说明；触发条件、概率与真实效果中的未知不因此消除。')
    if display['uncovered']:
        _print_event('未覆盖或未核验范围：', '；'.join(display['uncovered']))
    for explanation in display['explanations']:
        _print_event(explanation)
    _print_event('当前事件资料原文详情：', display['details'])
    if not display['action_ready']:
        _print_event('当前事件形状无法核验，暂停处理。')
        return False
    before = len(game.log)
    net_before = current_event_net_state(game) if 'shared_event' in display['details'] else None
    selected_index = None
    if display['automatic']:
        _print_event('自动事件：仅执行既有继续，不提供候选结果按钮。')
        game.resolve_automatic_event()
    else:
        for i, label in enumerate(display['choices']):
            _print_event(f'{i}: {label}')
        try:
            selected_index = int(_input_event('事件选项：'))
            game.choose_event(selected_index)
        except ValueError as exc:
            _print_event('事件处理未完成。')
            _print_event('错误原文详情：', repr(str(exc)))
            return
    _print_event(current_event_processing_summary(display, selected_index=selected_index))
    if net_before is not None:
        _print_event(current_event_net_change(net_before, current_event_net_state(game)))
    for line in game.log[before:]:
        _print_event('结算日志原文详情：', repr(line))


def print_evolution_assumptions():
    _print_event('练习假设：剧本进化最多两次；不同原技的角色进化与剧本进化额度分开，真实规则未知。')
    _print_event('距离条件仅按已持有的中/长距离直线与弯道四条白技链练习计数；同链至多一次，提示不算；不足两条为未知，台服计数规则未知。')


def print_final_skill_names(points, shop, evolution, lexicon):
    """Print final-shop labels and return the raw keys bound to visible row numbers."""
    projected_shop = project_cli_skill_shop(shop, lexicon)
    _print_event('终局技能点', points, '可购买：')
    if not projected_shop['rows'] and projected_shop['status'] == 'unknown':
        _print_event('  名称未收录；商店资料形状未知。')
    for number, row in enumerate(projected_shop['rows']):
        original = row['details']['original']
        cost = original.get('cost') if isinstance(original, dict) else None
        _print_event(f"  s {number}: {row['display']}，所需技能点：{cost if cost is not None else '未知'}")
        _print_event('    资料详情：原文／输入键', row['input_key'] or '未知', row['details'])
    projected_evolution = project_cli_skill_evolution(evolution, lexicon)
    print_evolution_assumptions()
    _print_event('进化候选（评分未知；条件、身份及历史未知时不可选择）：')
    for row in projected_evolution['rows']:
        reasons = '；'.join(row['reasons']) or '无'
        _print_event(f"  {row['target_id'] or '未知'} {row['original_name']} → {row['target_name']}：{row['eligibility']}，可选={row['selectable']}，原因={reasons}")
        _print_event('    资料详情：', row['details'])
    _print_event('缺失信息：', projected_evolution['gaps'], '历史：', projected_evolution['history_status'])
    _print_event('  资料详情：', projected_evolution['details'])
    return tuple(row['input_key'] if row['status'] == 'known' else None for row in projected_shop['rows'])


def _evolution_display_state(game):
    return deepcopy({
        field: getattr(game, field, None)
        for field in ('evolution_history', 'skills', 'skill_pt', 'log')
    })


def _print_evolution_settlement(before, after, target_id, revision, result):
    # Use the same decoded dictionary as saved history, with its exact ID and source-name checks.
    path = Path(__file__).with_name('practice_room') / 'presentation' / 'zh_cn.json'
    try:
        lexicon = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        lexicon = None
    projected = project_cli_evolution_settlement(
        before, after, target_id=target_id, revision=revision, result=result, lexicon=lexicon,
    )
    _print_event(projected['display'])
    _print_event('进化结算原文详情：', repr(projected['details']))


def _friend_outing_number(game):
    from practice_room.events import legacy_dispatch

    # Keep this read-only offer in step with Practice.friend_outing's native gate.
    if (not game._tucker_actions_enabled() or game.camp_training or 6 not in game.legal_actions()
            or (legacy_dispatch.uses_instances(game) and not legacy_dispatch.tucker_outing_stage_known(game))
            or not game.friend_unlocked or game.outing_stage >= 5):
        return None
    return game.outing_stage + 1


def _read_manual_action(game):
    """Read a normal action, or commit an available clinic or friend outing."""
    from practice_room.policies.unified import medical_target

    target = medical_target(game)
    prompt = '选择按钮编号；输入 c 处理未结算赛后来源冲突'
    if target is not None:
        rate = game.clinic_preview(target).success_probability * 100
        _print_event(f'\nm: 医疗 懒散（成功率 {rate:g}% 为练习假设，台服未知）', end='  ')
        prompt += '，或输入 m 医疗'
    outing_number = _friend_outing_number(game)
    if outing_number is not None:
        _print_event(f'\nf: 塔可外出第{outing_number}次', end='  ')
        prompt += '，或输入 f 塔可外出'
    raw = _input_event(f'\n{prompt}（Ctrl+C退出）：').strip()
    if raw.lower() == 'f':
        if outing_number is None:
            raise ValueError('塔可外出未开放或已完成。')
        game.friend_outing()
        return None
    if raw.lower() != 'm':
        return raw
    if target is None:
        raise ValueError('本回合医疗不可用。')
    result = game.clinic_visit(target)
    if result.success:
        _print_event('练习医疗成功，已解除 懒散。')
    else:
        _print_event('练习医疗未解除 懒散。')
    return None


def main():
    p = _SafeArgumentParser(
        prog='play.py',
        description='无人岛离线练习房（统一练习规则）。不会连接游戏。',
        epilog='选项名称与可选值是程序接口；规则来源存在争议时会明确标示。',
    )
    p.add_argument('--seed', type=int, default=1, help='练习随机种子（默认：1）')
    p.add_argument('--affinity', type=int, default=0, help='练习用相性值（默认：0）')
    p.add_argument('--race-source', choices=['gamewith', 'game8', 'unselected'], default='unselected', help='赛后冲突来源；资料冲突尚未裁决')
    p.add_argument('--ending-rule', choices=['final_evaluation', 'all_evaluations'], default=None, help='结局参考规则；不指定时保留来源冲突')
    p.add_argument('--auto', choices=['random', 'simple'], help='自动练习策略')
    p.add_argument('--event-policy', choices=['first', 'uniform'], help='自动模式必填的事件练习假设')
    args = p.parse_args()
    if args.auto:
        if not args.event_policy:
            p.error('使用 --auto 时必须指定 --event-policy；事件概率未知')
        g = Practice(args.seed, args.affinity,
                     race_conflict_source=None if args.race_source == 'unselected' else args.race_source,
                     ending_rule=args.ending_rule, preset_id=UNIFIED_PRESET,
                     episode_behavior=CURRENT_EPISODE_BEHAVIOR)
        rng, considered = random.Random(args.seed + 100000), set()
        while not g.done:
            automatic_step(g, args.auto, None, rng, considered, args.event_policy)
    else:
        g = Practice(args.seed,args.affinity,race_conflict_source=None if args.race_source == 'unselected' else args.race_source,ending_rule=args.ending_rule, preset_id=UNIFIED_PRESET,episode_behavior=CURRENT_EPISODE_BEHAVIOR)
        _print_event('这是离线练习房。默认第1名是用户设定的练习假设，并非真实名次；粉丝和赛后奖励是社区估计，URA奖励为跨剧本参考，完整资格未知；来源冲突未裁决。')
        last_records_turn = None
        while not g.done:
            if g.pending_events:
                if handle_pending_event(g) is False:
                    _print_event('CLI已受控停止；当前事件未知且未处理，不计为练习完成或收益。状态仅随返回的练习对象保留，未自动保存到磁盘。')
                    return g
                continue
            if g.final_shop:
                awakening = g.awakening_practice_view()
                if awakening.get('status') == 'practice_assumption' and awakening.get('level') == 5:
                    _print_event('觉醒 Lv5 是本地练习假设：对应技能以零提示开放购买，不代表已学习或真实账号觉醒。')
                else:
                    _print_event('觉醒状态未知（包括缺少资料的旧档）；不推断已学习或真实账号觉醒。', awakening.get('note', ''))
                shop = g.skill_shop()
                evolution = g.evolution_view()
                shop_keys = print_final_skill_names(g.skill_pt, shop, evolution, load_cli_skill_lexicon())
                name = _input_event('输入 s 编号购买（也可输入原键）；e 目标ID 进化；c 处理赛后来源冲突；留空结束：').strip()
                try:
                    if not name: g.finish_episode()
                    elif name.lower() == 'c': resolve_conflict_command(g)
                    elif name.startswith('e '):
                        target_id, revision = name[2:].strip(), evolution['revision']
                        before = _evolution_display_state(g)
                        result = g.evolve_skill(target_id, revision)
                        _print_evolution_settlement(
                            before, _evolution_display_state(g), target_id, revision, result,
                        )
                    else:
                        if name.startswith('s '):
                            number = name[2:].strip()
                            if not number.isascii() or not number.isdecimal():
                                raise ValueError('技能编号无效。')
                            index = int(number)
                            if index >= len(shop_keys) or shop_keys[index] is None:
                                raise ValueError('技能编号不存在或名称未收录。')
                            name = shop_keys[index]
                        g.buy_skill(name)
                except ValueError as exc: _print_event(exc)
                continue
            if g.planning:
                g.recommend()
                _print_event('命令行采用推荐设施。网页可手动选择。')
            view = g.view()
            stage = view.get('ura_stage')
            if g.turn != last_records_turn:
                print_records(view)
                last_records_turn = g.turn
            phase = URA_LABELS.get(stage, 'URA阶段未知') if stage else ('无人岛合宿' if view.get('camp') else '日常训练')
            _print_event(f'第{g.turn}/78回合 · {phase} 体力{g.hp}/{g.max_hp} 心情{g.mood} 练习分{g.score()}')
            if stage:
                expired = view.get('ura_expired_tickets')
                formula = {True: '采用合宿训练公式', False: '未采用合宿训练公式'}.get(view.get('camp_training'), '训练公式未知')
                _print_event(f"URA{formula}，岛训券不可用；进入时失效 {expired if expired is not None else '未知'} 张。")
            if g.turn in (74,76,78):
                _print_event('本回合必须参加URA比赛；默认第1名是用户练习假设；奖励及粉丝为社区参考，台服和资格未知。')
            _print_event(' / '.join(f'{n}{v}' for n,v in zip(LABELS,g.display_stats)))
            if g.goal:
                _print_event('必须参加：'+g.goal[1])
            for a in g.legal_actions():
                _print_event(f'{a}: {ACTIONS[a]}',end='  ')
            try:
                raw = _read_manual_action(g)
                if raw is None:
                    continue
                if raw.lower() == 'c':
                    resolve_conflict_command(g)
                    continue
                action = _parse_interactive_int(raw, '请输入上方显示的整数按钮编号，或输入 c 处理赛后来源冲突。')
                race_id = None
                if action == 7 and not g.goal and not g.ura_stage:
                    choices = optional_races.races_at(g.turn, game=g)
                    for race in choices:
                        _print_event(format_optional_race_choice(g.turn, race, g.fans_estimate, g.fans_complete))
                    race_id = _input_event('输入已收录赛事 ID；输入 ? 表示身份未知；留空取消：').strip()
                    if not race_id:
                        continue
                    if race_id == '?':
                        race_id = None
                race_rank = None
                rank_source = None
                if action == 7:
                    rank_text = _input_event('可输入正整数名次作为候选，仅供追溯；留空不记录候选。比赛仍按练习假设结算：').strip()
                    if rank_text:
                        race_rank = _parse_interactive_int(rank_text, '请输入整数名次，或留空使用第1名练习假设。')
                        rank_source = 'manual'
                g.step(action, race_id=race_id, race_rank=race_rank, rank_source=rank_source)
            except ValueError as exc:
                _print_event(exc)
        print_recent_log(g)
    _print_event(f'练习分：{g.score()}；目标达标{g.passed}/9；'+('存在明确目标失利' if g.failed else '无已记录的明确失利')+'；练习结束不代表真实育成通关。')
    print_records(g.view())


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        _print_event('\n已退出练习房。')
