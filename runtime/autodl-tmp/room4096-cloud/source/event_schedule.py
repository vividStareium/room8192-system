"""离线社区规则分类；未接入 engine，不表示台服或无人岛已验证。

资料：https://wikiwiki.jp/vip_umamusu/%E8%82%B2%E6%88%90%E5%85%A8%E8%88%AC
「育成中のイベント等 / ランダムイベント」：一般在行动前发生；行动前有固定
事件及夏合宿时不发生；6月前半合宿预告时通常不发生，但心情下降和名指导可发生。
切れ者事件可能与其他事件重叠。社区另提例外，不能把一般规则扩大为所有事件。

turn 使用练习日历：1..72 为三年每月前后半，35/59 为第二/三年6月前半。
调用者必须独立提供是否有行动前固定事件、是否为夏合宿、是否有合宿预告；
None 是未知，不能由回合或固定事件的其他时点推断。分类不是事件是否实际发生。
"""

SOURCE = 'https://wikiwiki.jp/vip_umamusu/%E8%82%B2%E6%88%90%E5%85%A8%E8%88%AC'
_CATEGORIES = {'ordinary', 'mood_down', 'good_instruction', 'sharp_condition', 'special', 'unknown'}


def classify(*, turn, category, fixed_before_action, in_summer_camp, summer_notice):
    """返回 status、basis、unknown、source；不抽样、不计算概率。

    ordinary 仅限调用方已确认属于所引页面一般随机事件、且无已知特殊例外。
    mood_down / good_instruction 是页面明示的合宿预告例外类别；
    sharp_condition 指页面称可能重叠的切れ者事件。special/unknown 不套通用规则。
    fixed_before_action、in_summer_camp、summer_notice 接受 True/False/None。
    not_excluded 仅表示所检查条件未排除，不能推断事件可发生或一定发生。
    """
    if type(turn) is not int or not 1 <= turn <= 72:
        raise ValueError('turn 必须是1至72的整数')
    if not isinstance(category, str) or category not in _CATEGORIES:
        raise ValueError('未知类别；不能隐式当作普通事件')
    for value in (fixed_before_action, in_summer_camp, summer_notice):
        if value is not None and type(value) is not bool:
            raise ValueError('事件及合宿标记必须为 True、False 或 None')
    if summer_notice is True and turn not in (35, 59):
        raise ValueError('合宿预告仅支持第二、三年6月前半')

    unknown = ['社区通用资料；无人岛及台服适用性未验证', '不判断发生概率或具体事件触发条件']
    if category in {'special', 'unknown', 'sharp_condition'}:
        basis = ('切れ者事件可能与其他事件重叠，具体限制未知' if category == 'sharp_condition'
                 else '特殊或未识别事件不能套用普通随机事件规则')
        return dict(status='unknown', basis=[basis], unknown=unknown, source=SOURCE)

    if category in {'mood_down', 'good_instruction'}:
        if (turn in (35, 59) and summer_notice is True
                and fixed_before_action is False and in_summer_camp is False):
            return dict(status='exception_possible',
                        basis=['6月前半合宿预告时，此类别是社区所列例外'],
                        unknown=unknown + ['例外不表示一定发生；其他固定事件或合宿下的适用性未确认'],
                        source=SOURCE)
        return dict(status='unknown', basis=['此例外类别在当前条件下的限制未确认'],
                    unknown=unknown, source=SOURCE)

    basis = []
    if fixed_before_action is True:
        basis.append('行动前有固定事件，普通随机事件通常不发生')
    if in_summer_camp is True:
        basis.append('夏合宿期间普通随机事件通常不发生')
    if turn in (35, 59) and summer_notice is True:
        basis.append('6月前半有合宿预告，普通随机事件通常不发生')
    if basis:
        return dict(status='usually_suppressed', basis=basis, unknown=unknown, source=SOURCE)

    if fixed_before_action is None or in_summer_camp is None:
        unknown.append('行动前固定事件或夏合宿状态未知')
    if turn in (35, 59) and summer_notice is None:
        unknown.append('6月前半合宿预告状态未知')
    if len(unknown) > 2:
        return dict(status='unknown', basis=['已知条件不足以分类'], unknown=unknown, source=SOURCE)
    return dict(status='not_excluded', basis=['所检查的一般互斥条件未出现'],
                unknown=unknown + ['其他例外、事件条件及重叠规则仍未全面确认'], source=SOURCE)
