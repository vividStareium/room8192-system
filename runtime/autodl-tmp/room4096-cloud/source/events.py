"""离线事件资料与近似；具体概率及冲突的证据边界见 event_rate_evidence。"""
import copy

from practice_room.events import positive_conditions

CHRONO = 'https://gamewith.jp/uma-musume/article/show/502422'
ISLAND_SOURCE = 'https://gamewith.jp/uma-musume/article/show/499493'
COMMON_SOURCE = 'https://wikiwiki.jp/vip_umamusu/全育成ウマ娘共通イベント'
BOND_SOURCE = 'https://game8.jp/umamusume/379325'
TUCKER = 'https://game8.jp/umamusume/700422'
TUCKER_ALT = 'https://umamusumelabo.com/chara_support/ssr-tuckerbryne'
TUCKER_GAMEWITH = 'https://gamewith.jp/uma-musume/article/show/504764'
RATE_SOURCE = 'https://uma-reference.b-cdn.net/guide/percentages-of-events'
SUPPORT_RATE_SOURCE = 'https://umamusume.wikiru.jp/index.php?%E8%82%B2%E6%88%90%E3%81%AE%E5%9F%BA%E7%A4%8E%E7%9F%A5%E8%AD%98'
REST_COMPARISON_SOURCE = SUPPORT_RATE_SOURCE
CRANE_SOURCE = 'https://uma-reference.b-cdn.net/guide/training-events/crane-game'
OFFICIAL_EVENT_SOURCE = 'https://support.umamusume.jp/faq/'
OUTING_ADJUSTMENT_SOURCE = 'https://altema.jp/umamusume/balancetyousei'
WISDOM_FAILURE_SOURCE = 'https://umamusume.wikiru.jp/index.php?%E8%82%B2%E6%88%90%E3%81%AE%E5%9F%BA%E7%A4%8E%E7%9F%A5%E8%AD%98'
BWIKI_CHRONO = 'https://wiki.biligame.com/umamusume/【璀璨的編篡者】時代創世'
BWIKI_TUCKER = 'https://wiki.biligame.com/umamusume/【本能有在咆哮嗎！？】塔可拜茵'
BWIKI_FESTIVAL = 'https://wiki.biligame.com/umamusume/繁星演唱会'
UNIQUE_LEVEL_SOURCE = 'https://gamewith.jp/uma-musume/article/show/260738'
TUCKER_VIP = 'https://wikiwiki.jp/vip_umamusu/タッカーブライン【本能は吼えているか！？】'


def christmas_evidence():
    """离线来源记录；不是可结算的规则，也不触发事件。

    游戏服与剧本差异、时间及成功奖励仍需证据。None 不表示零概率。
    """
    return copy.deepcopy({
        'date': [
            dict(turn=71, source=ISLAND_SOURCE, scope='日服无人岛专页：资深12月前半'),
            dict(turn=72, source=COMMON_SOURCE, scope='日服通用事件：资深12月后半'),
            dict(turn=72, source=UNIQUE_LEVEL_SOURCE, scope='日服固有等级通用页：资深12月后半'),
        ],
        'condition': [
            dict(source=CHRONO, scope='时代创世角色页', fans=120000,
                 caveat='页面列12万以上、部分角色8万；台服无人岛未实测'),
            dict(source=BWIKI_FESTIVAL, scope='繁星演唱会剧本，不是无人岛',
                 fans=120000, other_dirt_fans=80000, chairman_required=False),
            dict(source=COMMON_SOURCE, scope='日服通用', fans='约120000',
                 caveat='页面称12万有未发动例，精确边界待验证'),
        ],
        'rewards': [
            dict(source=CHRONO, success='无选项技能点+20；12万人以上固有Lv+1，是否叠加存在解释歧义',
                 failure='无选项技能点+20'),
            dict(source=COMMON_SOURCE, success='固有Lv+1', failure='技能点+20',
                 caveat='未列技能点不证明成功时排除技能点'),
        ],
        'probability': None,
        'probability_note': '以上资料未给事件发生或门槛成功的数值概率，不推定随机率。',
        'status': 'sources_conflict_TW_island_unverified',
    })


def event_rate_evidence():
    """供离线调用者读取的资料快照；返回独立副本，不做随机抽样或接入引擎。

    probability 是所引资料的社区估计，不是目标台服实测；None 是未知。
    current_practice 记录当前 engine 行为，不表示来源已验证该行为。
    """
    return copy.deepcopy({
        'support_occurrence': {
            'source': OFFICIAL_EVENT_SOURCE, 'probability': None,
            'evidence': '官方FAQ称未编成卡也可能出现，编成可大幅提高发生率；连续事件不保证完成，未给数值。',
            'current_practice': '非合宿非URA候选池以40%触发并在候选中均匀选择；未覆盖未编成卡。',
        },
        'support_success': {
            'source': SUPPORT_RATE_SOURCE,
            'underlying_source': 'https://www.youtube.com/watch?v=hUogKoCuU28',
            'probability': None,
            'evidence': '社区转述个人验证：特别周G-D+约32%、C-C+约53%、B-B+约71%、A-A+约76%；页面同时转述官方仅确认该特别周事件依赖根性。',
            'current_practice': '以显示属性400/600/800/1000分段，1000以上沿用76%；推广至其他卡和事件及精确边界均未经验证。',
        },
        'character_meal': {
            'source': 'https://gamewith.jp/uma-musume/article/show/502582',
            'analogy_source': RATE_SOURCE, 'probability': None,
            'evidence': '角色专页列成功和失败效果但未列概率；通用大吃事件10%发胖不能确认适用于此角色特殊失败分支。',
            'current_practice': '选择挑战后按成功90%、失败10%抽样，是通用事件的外推假设。',
        },
        'friend_post_training': {
            'source': RATE_SOURCE, 'card_source': TUCKER,
            'probability': {'event_given_training': 0.4, 'mood_given_event': 0.08},
            'evidence': 'Global社区指南给通用友人训练后事件40%、事件内心情提升约8%；塔可、无人岛及台服适用未知。',
            'current_practice': '引擎按40%触发；事件已触发后按8%提升、92%不提升抽样，均为通用友人外推到塔可的练习假设。',
        },
        'friend_unlock': {
            'source': TUCKER, 'probability': None,
            'evidence': '未找到塔可解锁事件触发概率和完整前置条件的可靠数字。',
            'current_practice': '满足引擎自身前置时每次7%是练习假设，不是实测。',
        },
        'rest': {
            'source': RATE_SOURCE, 'comparison_source': REST_COMPARISON_SOURCE,
            'probability': {'hp70': 0.25, 'hp50': 0.625, 'hp30': 0.10, 'hp30_night_owl': 0.025},
            'evidence': '选Global指南与当前引擎一致；日文Wiki另列25/60/15及30中20%夜ふかし，其附带2000次统计明确为2021-12-27调整前，统计数字本身也有算术矛盾；版本差异原因未证实。',
            'current_practice': '普通休息按以上四项抽样；合宿逻辑由引擎独立处理。',
        },
        'outing': {
            'source': RATE_SOURCE,
            'probability': {'karaoke': 0.35, 'walk': 0.30, 'shrine_small': 0.20, 'shrine_medium': 0.10, 'shrine_large': 0.05},
            'evidence': 'Global社区指南；角色、版本与台服适用未知；日本Wiki列目的地但不确认相同权重。',
            'current_practice': '引擎普通外出按这些桶抽样；友人与合宿外出不使用此表。',
        },
        'crane': {
            'source': RATE_SOURCE, 'eligibility_source': CRANE_SOURCE,
            'probability': {'after_ordinary_outing': 0.25, 'catch_three': None},
            'evidence': 'Global指南称普通角色外出后约25%，另一篇称经典年起每年可一次；娃娃数量取决于小游戏操作，未给抓中三个的概率。',
            'current_practice': 'turn>=25普通外出时25%，整局最多一次，出现后固定抓到3个；次数、共存与固定操作均是练习假设。',
        },
        'training_failure': {
            'source': RATE_SOURCE, 'comparison_source': REST_COMPARISON_SOURCE,
            'probability': {'worst_given_failure_1_19': 0.0, 'worst_given_failure_20_79': 0.30, 'worst_given_failure_80_100': 1.0},
            'evidence': '此表是耗体力训练已失败后的条件概率，不是总体失败率；普通/严重失败各选择的条件分布见 training_failure。日文Wiki还列普通下选体力+10，Global表未列，分支完整性有冲突。',
            'current_practice': '失败等级按原社区阈值。当前 v4 两种下选的练习上手机会均为10%，其余效果维持原分布；旧合同仍用原表。普通智力失败另按日服社区资料体力+5，岛训不套用。无人岛台服未验证。',
        },
        'character_outing': {
            'source': OUTING_ADJUSTMENT_SOURCE, 'probability': None, 'simulated_probability': 1.0,
            'evidence': '日服2023调整：普通外出限定育成事件最多5次；实际发生概率未知，与抓娃娃是否竞争未知，场景事件可能阻止发生；无人岛台服适用未知。',
            'current_practice': '普通角色外出独立于40%随机池，前五个未用事件可用时模拟必定入队（simulated_probability=1.0）是练习假设，不是真实发生概率；五个事件每局最多各一次、总计最多5次；本局顺序按seed独立均匀洗牌。友人、合宿及URA外出不触发；与抓娃娃及其他事件共存、暂不排除场景事件及洗牌顺序均为练习假设，无人岛台服适用未知。',
        },
    })

def chrono_festival_condition(turn, fans, chairman_bond=None):
    """Chrono 的社区条件：True/False/None（信息不足）；引擎按练习估计调用。

    仅支持情人节和感谢祭。None 代表未知；不能把未知当作零。
    来源：角色 CHRONO、无人岛 ISLAND_SOURCE、通用 COMMON_SOURCE、绿色=60 BOND_SOURCE。
    """
    if type(turn) is not int or turn not in (51, 55):
        raise ValueError('只支持情人节和感谢祭回合')
    for value in (fans, chairman_bond):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError('人数和羁绊必须是非负整数或未知')
    if chairman_bond is not None and chairman_bond > 100:
        raise ValueError('理事长羁绊不能超过100')
    threshold = 60000 if turn == 51 else 70000
    if fans is not None and fans < threshold:
        return False
    if turn == 55 and chairman_bond is not None and chairman_bond < 60:
        return False
    if fans is None or (turn == 55 and chairman_bond is None):
        return None
    return True

def option(label, **effect):
    return dict(label=label, effect=effect)

FIXED = {
    25: ('新年の抱負', [option('预测金杯：智力+25', stats=[0,0,0,0,25]), option('谈话活动：体力+20', hp=20), option('抽奖：技能点+20', pt=20)]),
    40: ('夏合宿（2年目）', [option('请教大鸣大放：力量+10', stats=[0,0,10,0,0]), option('请教迷人景致：意志力+10', stats=[0,0,0,10,0])]),
    49: ('初詣', [option('体力+30', hp=30), option('五项属性+8', stats=[8]*5), option('技能点+35', pt=35)]),
    51: ('情人节：粉丝条件是否满足？', [option('条件满足：固有技能等级变化+1',unique_gain=1), option('条件未满足：技能点+20',pt=20)]),
    55: ('粉丝感谢祭：条件是否满足？', [option('条件满足：心情+1、固有技能等级变化+1，解除已收录负面状态',mood=1,unique_gain=1,clear_known_bad=True), option('条件未满足：体力-5、技能点+25',hp=-5,pt=25)]),
}

def event(title, choices, source, note=''):
    return dict(title=title, choices=copy.deepcopy(choices), source=source, note=note)

def fan_letter():
    """日服参考；解除与保留为非实测的练习分支。"""
    base = dict(mood=1, pt=30)
    choices = [dict(label='自动结果', effect={}, outcome_kind='random', outcomes=[
        dict(label='练习假设：解除懒散', effect=base.copy()),
        dict(label='练习假设：保留懒散', effect=base.copy())])]
    item = event('ファンレター / 粉丝来信', choices,
        'https://gamewith.jp/uma-musume/article/show/502422 | '
        'https://wikiwiki.jp/vip_umamusu/全育成ウマ娘共通イベント',
        '日服资料：心情+1、技能点+30；VIP列懒散可能解除，GameWith未列。'
        '解除条件及真实概率未知；练习内部等概率抽取解除或保留，仅为模拟假设，非实测结论。懒散对训练及医疗的真实效果未建模。'
        '实际触发条件、日期、次数、概率及台服无人岛适用性未知。'
        '练习假设：非固定事件、非合宿及非URA且无待处理事件的回合开始独立抽取4%，'
        '每局至多一次；与原40%随机池独立，4%不是实测值。')
    item.update(kind='fan_letter_practice', random_event_id='fan_letter_practice_v1',
                probability=None, schedule_simulated_probability=0.04)
    return item


def fixed(turn):
    title, options = FIXED[turn]
    if turn in (51,55):
        return event(title, options, CHRONO+' | '+ISLAND_SOURCE+' | '+COMMON_SOURCE+' | '+BOND_SOURCE,
                     ('资深级行动前；Chrono 情人节粉丝≥60000；感谢祭粉丝≥70000且理事长羁绊绿色≥60。'
                      '使用练习粉丝估计和理事长羁绊判定；条件未知时保留unknown；成功仅清除已收录负面状态。'
                      '社区资料非台服实测。'))
    if turn==40:
        return event(title,options,CHRONO+' | https://kamigame.jp/umamusume/page/169780294574988416.html',
                     '经典级8月后半行动前；该回合结束后另有合宿结束事件。无人岛台服时点尚未实测。')
    return event(title, options, CHRONO, '固定日历事件；选项不消耗回合。')

ISLAND_CHOICE_ROWS = (
    ('艾尼风神', 'アイネスフウジン', '王道一途', '正面突破'),
    ('黄金城市', 'ゴールドシチー', '昂る鼓動', '込み上げる熱'),
    ('目白莱恩', 'メジロライアン', 'トップギア', 'キレる脚'),
    ('樱花千代王', 'サクラチヨノオー', '影従打破', 'アグレッシブ'),
    ('玉藻十字', 'タマモクロス', '尻尾の滝登り', '尻尾上がり'),
    ('塔可拜茵', 'タッカーブライン', 'アガッてきた！', 'ペースアップ'),
)
ISLAND_CHOICE_NOTE = (
    '练习假设：资深9月前半（第65回合）行动前，其他固定事件先于本事件；同回合真实前后顺序未知。'
    'Game8与GameWith事件专页写9月前半；GameWith总攻略写9月后半；'
    '神游戏部分表写10月前半、同页亦写9月前半结束。繁中台服时序及实际行动前后未知。'
    '所选角色或其支援卡在编为金，否则为白；身份不足保留unknown。')

def island_choice():
    item = event('トレセン島のススメ',
        [option(f'{name}：在编 {gold} / 未编 {white} 提示Lv+1')
         for name, jp, gold, white in ISLAND_CHOICE_ROWS],
        'https://game8.jp/umamusume/701245 | https://gamewith.jp/uma-musume/article/show/505108 | '
        + ISLAND_SOURCE + ' | https://kamigame.jp/umamusume/page/375404365806094766.html', ISLAND_CHOICE_NOTE)
    item.update(kind='island_choice', occurrence_turn=65)
    return item


def friend_unlock():
    return event('燃やせ！エクササイズ！', [
        option('牛排：体力+32、心情+1、技能点+13、幸运体质、羁绊+5', hp=32, mood=1, pt=13, bond=5, condition='幸运体质', unlock=True),
        option('生火：心情+1、速耐意志+6、直线回复提示Lv+5、幸运体质、羁绊+5', mood=1, stats=[6,6,0,6,0], hint=['直线回复',5], bond=5, condition='幸运体质', unlock=True),
    ], TUCKER + ' | ' + BWIKI_TUCKER + ' | https://wiki.biligame.com/umamusume/燃やせ！エクササイズ！', '数值按满凸无人岛资料；BWiki出行1为解锁事件，HP20~32、技能点10~13，未给发生概率；现实现对代码列出的六种负面状态，在新获得且此前未持有该状态时拦截一次并消耗幸运体质；重复获得负面状态及特例的规则未知。')

def friend_training_followup():
    return event('塔可训练后事件：心情是否提升？', [
        option('心情提升：耐力+6、羁绊+5、次回合得意率+20、心情+1', stats=[0,6,0,0,0], bond=5, boost=20, mood=1),
        option('心情未提升：耐力+6、羁绊+5、次回合得意率+20', stats=[0,6,0,0,0], bond=5, boost=20),
    ], TUCKER + ' | ' + TUCKER_ALT + ' | ' + RATE_SOURCE,
       '耐力+6为日服满凸无人岛社区参考，已含卡片加成，不应再次乘算。Global通用友人训练后事件内心情提升约8%；外推到塔可仅为练习假设，台服和无人岛适用未知。')


def tucker_classic_new_year_reference():
    """资料模板，调用方需证明第25回合及此前已开放塔可外出；此处不发奖。"""
    return event('タッカーブラインとの絆・大秘境を往け', [
        option('满凸参考：体力+24、心情+1、速度+13、端緒提示+3、羁绊+5',
               hp=24, mood=1, stats=[13,0,0,0,0], hint=['端緒',3], bond=5),
    ], BWIKI_TUCKER + ' | https://wiki.biligame.com/umamusume/タッカーブラインとの絆・大秘境を往け | ' + TUCKER_VIP + ' | ' + TUCKER_GAMEWITH,
       '经典级1月前半且已开放塔可外出时发生；满凸无人岛场景链接参考，台服未实测。'
       '是否接线、顺序和去重由引擎负责；此函数只返回候选。')


def tucker_ending_reference(outings_complete):
    """资料模板，调用方需证明育成结束、目标全达成及友人卡身份。"""
    if type(outings_complete) is not bool:
        raise ValueError('外出完成状态必须为布尔值；未知时不得选分支')
    amount, points = (19, 65) if outings_complete else (13, 52)
    title = '君がいたから' if outings_complete else '君のおかげだ'
    return event(title, [option('满凸参考', stats=[amount,amount,0,amount,0], pt=points)],
                 TUCKER_VIP + (' | ' + BWIKI_TUCKER + ' | https://wiki.biligame.com/umamusume/君がいたから' if outings_complete else ''),
                 '育成结束且初始目标全达成，按五次外出是否完成区分；满凸无人岛参考，'
                 '条件不明时不得选分支；接线和去重由引擎负责，台服未实测。')

def outing(stage):
    note = ('练习房满凸卡参考日服资料；GameWith列加成范围，Uma娘ラボ列对应上端；'
            '与Game8不一致的字段保留来源记录，优先采用前两者一致的值；无人岛台服未验证。') if stage in (1,2,3) else '满凸无人岛数据；标题存在来源差异，效果按共同数据。'
    disagreement = None
    if stage == 1:
        opts=[option('GameWith/Uma娘ラボ参考（Game8有分歧）：上限+4、体力+32、心情+1、耐力+45、次回合得意率+20、羁绊+5', max_hp=4,hp=32,mood=1,stats=[0,45,0,0,0],boost=20,bond=5)]
        disagreement = dict(source=TUCKER, field='stats', reported={'speed':39}, selected={'stamina':45})
    elif stage == 2:
        opts=[option('GameWith/Uma娘ラボ参考（Game8有分歧）：体力+32、心情+1、速度+39、活路を拓く！提示+2、次回合得意率+20、羁绊+5',hp=32,mood=1,stats=[39,0,0,0,0],hint=['活路を拓く！',2],boost=20,bond=5)]
        disagreement = dict(source=TUCKER, field='stats_and_hint', reported={'stamina':45, 'hint':'未列'}, selected={'speed':39, 'hint':['活路を拓く！',2]})
    elif stage == 3:
        opts=[option('上·GameWith/Uma娘ラボ参考（Game8羁绊有分歧）：体力+80、心情+1、次回合得意率+30、羁绊+30',hp=80,mood=1,boost=30,bond=30),
              option('下：心情+1、五项+10、技能点+13、次回合得意率+30、羁绊+5',mood=1,stats=[10]*5,pt=13,boost=30,bond=5)]
        disagreement = dict(source=TUCKER, field='upper_bond', reported=5, selected=30)
    elif stage == 4:
        opts=[option('体力+40、心情+1、耐力意志+19、次回合得意率+20、羁绊+5',hp=40,mood=1,stats=[0,19,0,19,0],boost=20,bond=5)]
    elif stage == 5:
        opts=[option('体力+48、心情+1、力量+39、パスファインダー提示+3、次回合得意率+120、羁绊+5',hp=48,mood=1,stats=[0,0,39,0,0],hint=['パスファインダー',3],boost=120,bond=5)]
    else:
        raise ValueError('外出阶段无效')
    result = event(f'塔可外出第{stage}次', opts, TUCKER_GAMEWITH + ' | ' + TUCKER_ALT + ' | ' + TUCKER + ' | ' + BWIKI_TUCKER,
                   note + ' BWiki将解锁事件列为出行1，正式第1~5次对应出行2~6；区间涉及卡片事件加成，不能用于推断任意卡等级。')
    if disagreement:
        result['source_disagreements'] = [disagreement]
        result['reference_selection'] = dict(sources=[TUCKER_GAMEWITH, TUCKER_ALT],
            rationale='两站对应事件与效果一致；GameWith列随卡片加成变化的范围，练习房使用满凸卡范围上端；Game8不同或未列。',
            status='community_reference_TW_unverified')
    return result

def outing_bonus():
    return event('塔可外出后的赠礼', [option('开拓之书：技能点+3、开拓点+80',pt=3,pioneer=80), option('照片集：技能点+3',pt=3)], TUCKER + ' | ' + TUCKER_ALT + ' | ' + OFFICIAL_EVENT_SOURCE, '日服Uma娘ラボ满凸参考两项技能点均+3，勿再次乘算；日服官方FAQ：资深级7月前半起不发生，台服适用未验证。')

def guest_arrival(phase):
    return event(f'第{phase}次评价后嘉宾是否加入？', [option('加入3人（种类按参考模型均匀取样）', guests=3), option('本次没有加入', guests=0)],
                 'https://wikiwiki.jp/vip_umamusu/無人島へようこそ%20-DESIGN%20YOUR%20ISLAND-',
                 '社区称有时加入，概率未知；嘉宾类型与站位采用参考近似。')

def christmas_date():
    return event('圣诞事件时间存在来源冲突',[
        option('推荐·无人岛 GameWith：12月前半',christmas_turn=71),
        option('通用社区资料：12月后半（对照）',christmas_turn=72)],
        ISLAND_SOURCE+' | '+COMMON_SOURCE,
        '无人岛专页列12月前半；通用资料记后半，原因未知。日期冲突保留unknown；未实测台服。')

def christmas():
    return event('圣诞：粉丝条件是否满足？',[
        option('条件满足的来源候选：技能点+20，固有技能等级变化+1',pt=20,unique_gain=1),
        option('条件未满足：技能点+20',pt=20)], CHRONO+' | '+COMMON_SOURCE,
        '角色页列12万人（部分角色8万）；通用Wiki称12万附近有不发例，精确边界待核。'
        '角色页列技能点+20及固有升级，通用Wiki列成功升级、失败+20，两站列法不同，'
        'Wiki未列不等于排除；成功时是否同时得点待核实；'
        '练习引擎选用资深级12月前半（turn 71）及角色页解释：无条件发技能点+20；'
        '粉丝估计完整时按≥120000自动判定固有等级+1；条件未知时固有等级保留unknown。'
        '日期与成功时是否兼得技能点仍有来源冲突，上述是练习参考选择而非台服实测。'
        '五星固有初始Lv3已记录，后续等级依练习分支。')

# 事件效果是社区页面列出的基础值；支援卡事件加成仍未建模。
CARD_CHAINS = [
 ('北部玄驹','https://gamewith.jp/uma-musume/article/show/266299',[
  ('輝き追いかけて',[option('心情+1、速度力量智力+2、羁绊+5',mood=1,stats=[2,0,2,0,2],card_bond=5)]),
  ('情けは人のためならず',[option('上：体力+10、心情+1、羁绊+5',hp=10,mood=1,card_bond=5),option('下·普通结果：速度+5、直線巧者提示+1、羁绊+5',stats=[5,0,0,0,0],hint=['直線巧者',1],card_bond=5),option('下·较好结果：速度+10、直線巧者提示+3、羁绊+5',stats=[10,0,0,0,0],hint=['直線巧者',3],card_bond=5)]),
  ('2人で行くこの花道',[option('成功：速度力量+5、弧線のプロフェッサー提示+1、羁绊+5',stats=[5,0,5,0,0],hint=['弧線のプロフェッサー',1],card_bond=5),option('大成功：速度力量+10、弧線のプロフェッサー提示+3、羁绊+5',stats=[10,0,10,0,0],hint=['弧線のプロフェッサー',3],card_bond=5)])]),
 ('岛川乔登','https://gamewith.jp/uma-musume/article/show/316746',[
  ('距離感とかあるし',[option('DIYに挑戦！：速度+10、耐力+5、羁绊+5',stats=[10,5,0,0,0],card_bond=5),option('イメチェン☆着回しオトナコーデ：体力+10、羁绊+5',hp=10,card_bond=5)]),
  ('自分アゲてーし',[option('速度+10、技能点+10',stats=[10,0,0,0,0],pt=10)]),
  ('すげー娘はすげーし',[option('成功：体力-10、速度+15、好転一息提示+3',hp=-10,stats=[15,0,0,0,0],hint=['好転一息',3]),option('失败：体力-10、速度+10、直线回复提示+3',hp=-10,stats=[10,0,0,0,0],hint=['直线回复',3])])]),
 ('成田白仁','https://gamewith.jp/uma-musume/article/show/302466',[
  ('いつかの標的',[option('耐力+10',stats=[0,10,0,0,0])]),
  ('池の覇者',[option('上·成功：体力上限+4、耐力+10、テンポアップ提示+1、羁绊+5',max_hp=4,stats=[0,10,0,0,0],hint=['テンポアップ',1],card_bond=5),option('上·失败：意志+10、羁绊-5',stats=[0,0,0,10,0],card_bond=-5),option('下：智力+10、羁绊+5',stats=[0,0,0,0,10],card_bond=5)]),
  ('戦場の心得',[option('体力-5、耐力+5、力量+5、ハヤテ一文字提示+2、羁绊+5',hp=-5,stats=[0,5,5,0,0],hint=['ハヤテ一文字',2],card_bond=5)])]),
 ('天狼星象征','https://xn--gck1f423k.xn--1bvt37a.tools/supports/20038/event',[
  ('問題児たちの王',[option('意志+15、羁绊+5',stats=[0,0,0,15,0],card_bond=5)]),
  ('水と油',[option('上·成功：速度力量+15、羁绊+5',stats=[15,0,15,0,0],card_bond=5),option('上·失败：体力-5、速度+10、羁绊-5',hp=-5,stats=[10,0,0,0,0],card_bond=-5),option('下：技能点+20、巧みなステップ提示+1、羁绊+5',pt=20,hint=['巧みなステップ',1],card_bond=5)])]),
 ('美妙姿势','https://gamewith.jp/uma-musume/article/show/257451',[
  ('素敵な♪練習日和',[option('上：智力+5、技能点+20、羁绊+5',stats=[0,0,0,0,5],pt=20,card_bond=5),option('中：速度+10、耐力+5',stats=[10,5,0,0,0]),option('下：练习上手、羁绊+5',condition='练习上手',card_bond=5)]),
  ('素敵な♪ライブ日和',[option('体力+10、技能点+10',hp=10,pt=10)]),
  ('素敵な♪レース日和',[option('GameWith·成功：体力-10、意志+5、智力+10、技能点+15、スピードスター提示+3',hp=-10,stats=[0,0,0,5,10],pt=15,hint=['スピードスター',3]),option('GameWith·失败 / Game8下位提示：体力-10、意志+5、智力+5、技能点+5、抜け出し準備提示+1',hp=-10,stats=[0,0,0,5,5],pt=5,hint=['抜け出し準備',1]),option('Game8·金提示Lv1：体力-10、意志+5、智力+5、技能点+5、スピードスター提示+1',hp=-10,stats=[0,0,0,5,5],pt=5,hint=['スピードスター',1]),option('Game8·金提示Lv3：体力-10、意志+5、智力+5、技能点+5、スピードスター提示+3',hp=-10,stats=[0,0,0,5,5],pt=5,hint=['スピードスター',3])])]),
]

# 按事件精确定位；只记录已打开核对的页面，未列概率不等于等概率。
BWIKI_CARD_EVENTS = {
    (0, 0): 'https://wiki.biligame.com/umamusume/北部玄驹/輝き追いかけて',
    (0, 1): 'https://wiki.biligame.com/umamusume/北部玄驹/情けは人のためならず',
    (0, 2): 'https://wiki.biligame.com/umamusume/北部玄驹/2人で行くこの花道',
    (1, 0): 'https://wiki.biligame.com/umamusume/距離感とかあるし',
    (1, 1): 'https://wiki.biligame.com/umamusume/自分アゲてーし',
    (1, 2): 'https://wiki.biligame.com/umamusume/すげー娘はすげーし',
    (2, 1): 'https://wiki.biligame.com/umamusume/池の覇者',
    (2, 0): 'https://wiki.biligame.com/umamusume/いつかの標的',
    (2, 2): 'https://wiki.biligame.com/umamusume/戦場の心得',
    (3, 1): 'https://wiki.biligame.com/umamusume/水と油',
    (3, 0): 'https://wiki.biligame.com/umamusume/問題児たちの王',
    (4, 0): 'https://wiki.biligame.com/umamusume/美妙姿势/素敵な♪練習日和',
    (4, 1): 'https://wiki.biligame.com/umamusume/美妙姿势/素敵な♪ライブ日和',
    (4, 2): 'https://wiki.biligame.com/umamusume/美妙姿势/素敵な♪レース日和',
}

def card_event(index, stage):
    name, source, chain = CARD_CHAINS[index]
    title, opts = chain[stage]
    e = event(name+' · '+title, opts, source, '来源基础值；事件加成未计入。部分成败分支使用按卡片类型属性推广的练习假设。')
    if (index, stage) in BWIKI_CARD_EVENTS:
        e['source'] += ' | ' + BWIKI_CARD_EVENTS[index, stage]
        e['note'] += ' BWiki列事件效果，未列真实触发率或成功率；练习抽样不能视为真实概率。'
    if index == 4 and stage == 2:
        e['source'] += ' | https://game8.jp/umamusume/372306'
        e['note'] += ' 练习选用GameWith的两种自动结果：金提示+3时智力+10、技能点+15；下位提示+1时智力+5、技能点+5。Game8另列金提示+1或+3均为智力+5、技能点+5；来源分歧未决。GameWith按结果分别列完整效果，BWiki事件页亦列前者金提示结果，故暂作练习参考；来源可能同源，台服及版本未验证，真实成功率未知。'
    if index == 2 and stage == 1:
        e['source'] += ' | https://altema.jp/umamusume/support/167 | https://www.wpstud.com/UmaMusume/event/UmaEventsp.htm'
        e['note'] += ' GameWith、Altema列失败羁绊-5；wpstud汇总列+5，练习采用前两者，台服实测未知。'
    e['card_index'] = index
    return e


def attach_community_weights(choice, weights):
    outcomes = choice["outcomes"]
    if len(weights) != len(outcomes) or abs(sum(weights) - 1) > 1e-9:
        raise ValueError("社区概率和结果对不上")
    for outcome, weight in zip(outcomes, weights):
        outcome["probability"] = weight
        outcome["probability_kind"] = "community_approximate"
    choice["probability_kind"] = "community_approximate"
    return choice


def _stat_loss(index, amount):
    stats = [0] * 5
    stats[index] = -amount
    return stats


def training_failure(stat_index, worst):
    """普通失败和严重失败。分支概率来自社区近似，不是官方公布值。"""
    if type(stat_index) is not int or not 0 <= stat_index < 5 or (isinstance(worst, int) and not isinstance(worst, bool)):
        raise ValueError("失败项目无效")
    names = ["速度", "耐力", "力量", "意志", "智力"]
    name = names[stat_index]
    rate_source = "https://uma-reference.b-cdn.net/guide/percentages-of-events"

    def weighted(label, rows):
        outcomes = [dict(label=text, effect=effect) for _weight, text, effect in rows]
        choice = dict(label=label, effect={}, outcomes=outcomes, outcome_kind="random")
        return attach_community_weights(choice, [row[0] for row in rows])

    if not worst:
        top = weighted("上：轻伤处理", [
            (0.92, f"心情-1，{name}-5", dict(mood=-1, stats=_stat_loss(stat_index, 5))),
            (0.08, f"心情-1，{name}-5，并获得练习下手", dict(mood=-1, stats=_stat_loss(stat_index, 5), condition="练习下手")),
        ])
        bottom = weighted("下：硬撑", [
            (0.30, f"心情-1，{name}-10", dict(mood=-1, stats=_stat_loss(stat_index, 10))),
            (0.55, f"心情-1，{name}-10，并获得练习下手", dict(mood=-1, stats=_stat_loss(stat_index, 10), condition="练习下手")),
            (0.15, "获得练习上手", dict(condition="练习上手")),
        ])
        title = "お大事に！"
        note = "这是普通失败。上、下由你选；选完后系统按大约概率结算。上大约92%只掉心情和5点，大约8%另得练习下手。下大约30%掉10点，大约55%另得练习下手，大约15%获得练习上手。这些是社区近似，不是官方公布值。"
    else:
        top = weighted("上：先停一下", [
            (0.5, f"心情-3，体力+10，{name}-10，再随机两项-10", dict(mood=-3, hp=10, stats=_stat_loss(stat_index, 10), random_stats={"count": 2, "value": -10})),
            (0.5, f"心情-3，体力+10，{name}-10，再随机两项-10，并获得练习下手", dict(mood=-3, hp=10, stats=_stat_loss(stat_index, 10), random_stats={"count": 2, "value": -10}, condition="练习下手")),
        ])
        bottom = weighted("下：继续硬撑", [
            (0.97, f"心情-3，{name}-10，再随机两项-10，并获得练习下手", dict(mood=-3, stats=_stat_loss(stat_index, 10), random_stats={"count": 2, "value": -10}, condition="练习下手")),
            (0.03, "体力+10，并获得练习上手", dict(hp=10, condition="练习上手")),
        ])
        title = "無茶は厳禁！"
        note = "这是严重失败。失败率低于20%时不会出现；20%到79%的失败里大约30%是严重失败；80%及以上这次失败都是严重失败。上选项大约各一半是否另得练习下手；下选项大约97%是重伤，大约3%获得练习上手。这些是社区近似，不是官方公布值。"
    result = event(title, [top, bottom], rate_source, note)
    result["failure_stat"] = stat_index
    result["failure_worst"] = bool(worst)
    return result


def _positive_condition_branches(choice, weighted):
    """Use a single outcome draw, including when a status used to be a branch."""
    outcomes = [dict(row, probability=weight, probability_kind='practice_assumption')
                for row, weight in weighted]
    return dict(choice, outcomes=outcomes, rate_model=positive_conditions.BASIS,
                probability_kind='practice_assumption')


def _positive_training_failure(item, choices):
    stat, worst = item.get('failure_stat'), item.get('failure_worst')
    if type(stat) is not int or not 0 <= stat < 5 or type(worst) is not bool:
        return None
    reference = training_failure(stat, worst)
    if item['title'] != reference['title'] or choices != reference['choices']:
        return None
    top, bottom = choices
    rate = positive_conditions.PROBABILITY
    if worst:
        injury, relief = bottom['outcomes']
        # Keep severe losses at 97% and HP+10 at 3%. The two training
        # statuses cannot coexist, so 7% of the injury path switches status.
        switched = dict(label=injury['label'].replace('练习下手', '练习上手'),
                        effect=dict(injury['effect'], condition='练习上手'))
        rows = [(injury, 1 - rate), (switched, rate - 0.03), (relief, 0.03)]
        note = ('严重失败的原练习门槛：失败率低于20%不出现，20%到79%的失败里约30%出现，80%及以上的失败均为严重失败。'
                '上选仍等权；下选90%为重伤效果加下手，7%为重伤效果加上手，3%为体力+10加上手；上手总计10%。')
    else:
        penalty, bad, good = bottom['outcomes']
        # The 15% no-penalty path stays intact as 5% no status and 10% good.
        rows = [(penalty, 0.30), (bad, 0.55),
                (dict(label='无额外变化', effect={}), 0.15 - rate), (good, rate)]
        note = '普通失败上选沿用原社区参考；下选30%减属性和心情、55%另得下手、5%无额外变化、10%获得上手。'
    return [top, _positive_condition_branches(bottom, rows)], note


def current_positive_condition_effects(item):
    """Derive v4 effects and probabilities without changing raw queue templates."""
    choices = item['choices']
    failure = _positive_training_failure(item, choices)
    note = item.get('note', '')
    if failure is not None:
        choices, note = failure
    elif (item.get('kind') == 'chrono_training_practice'
          and item.get('random_event_id') == 'chrono_training_practice_0'
          and len(choices) == 1 and len(choices[0].get('outcomes', ())) == 2):
        plain, bonus = choices[0]['outcomes']
        if (positive_conditions.identity(bonus['effect'].get('condition')) == '切れ者'
                and plain['effect'] == {k: v for k, v in bonus['effect'].items() if k != 'condition'}):
            rate = positive_conditions.PROBABILITY
            choices = [_positive_condition_branches(choices[0], [(plain, 1 - rate), (bonus, rate)])]

    opportunities = []
    for index, choice in enumerate(choices):
        effect = choice.get('effect')
        if not isinstance(effect, dict):
            effect = {}
        names = dict.fromkeys((
            positive_conditions.identity(effect.get('condition')),
            positive_conditions.identity(positive_conditions.candidate(effect.get('random_condition'))),
            *positive_conditions.preweighted(choice),
        ))
        names.pop(None, None)
        opportunities.extend(dict(choice_index=index, condition=name, probability=positive_conditions.PROBABILITY,
                                  probability_basis=positive_conditions.BASIS, real_probability=None)
                             for name in names)
    if not opportunities:
        return item
    # These two legacy templates are also saved verbatim in pending queues.
    # The old no-award wording stays in the raw template, not the v4 view.
    if item['title'] == 'ファインダーを覗いて':
        note = '两个选项的属性是固定效果；社区称状态可能出现，未给数字。'
    elif item['title'] == '名指導':
        note = '智力+10是固定效果；练习上手没有查到社区概率。'
    alias_note = ('聪明伶俐（天赋异禀）是同一状态。'
                  if any(row['condition'] == '切れ者' for row in opportunities) else '')
    return dict(item, choices=choices, positive_condition_practice=opportunities,
                note=' '.join(filter(None, (note, positive_conditions.NOTE, alias_note))))



STAT_NAMES = ["速度", "耐力", "力量", "意志", "智力"]
SUPPORT_STAT = {0: 0, 1: 0, 2: 1, 3: 3, 4: 4}


def support_event_success_rate(stat):
    """特别周个人样本外推的练习模型；其他卡及档位边界未验证。

    来源：SUPPORT_RATE_SOURCE（转述 https://www.youtube.com/watch?v=hUogKoCuU28）。
    结果不是官方公式，不证明任何特定卡或繁中台服概率。
    """
    if isinstance(stat, bool) or not isinstance(stat, int) or stat < 0:
        raise ValueError("对应属性无效")
    if stat < 400:
        return 0.32, "G到D+"
    if stat < 600:
        return 0.53, "C到C+"
    if stat < 800:
        return 0.71, "B到B+"
    if stat < 1000:
        return 0.76, "A到A+"
    return 0.76, "S及以上，样本只到A+，沿用76%"


def mark_support_stat(choice, stat_index, better_index):
    choice["rate_model"] = "support_stat"
    choice["stat_index"] = stat_index
    choice["better_index"] = better_index
    return choice


def classify_event(item):
    """Normalize collected records without presenting outcomes as game choices."""
    import copy
    item = copy.deepcopy(item)
    if item.get('_classified'):
        return item
    choices, title = item['choices'], item['title']
    def group(label, values, kind='random'):
        return dict(label=label, effect={}, outcomes=values, outcome_kind=kind)
    card = item.get('card_index')
    if item.get('category') is None and card is not None:
        stat = SUPPORT_STAT.get(card)
        if title.endswith('情けは人のためならず'):
            choices = [choices[0], mark_support_stat(group('下', choices[1:]), stat, 1)]
        elif card == 2 and title.endswith('池の覇者'):
            # Preserve the two story choices; success/failure is rolled by the engine.
            choices = [mark_support_stat(group('すごいオーラだ！', choices[:2]), stat, 0), choices[2]]
            choices[1]['label'] = '力押し過ぎないか……？'
        elif card == 3 and title.endswith('水と油'):
            # Japanese source wording; Traditional Chinese option text is unverified.
            choices = [mark_support_stat(group('ルドルフの全体重視な意見に同意する', choices[:2]), stat, 0), choices[2]]
            choices[1]['label'] = 'シリウスの個人重視な意見に同意する'
        elif title.endswith(('池の覇者', '水と油')):
            choices = [mark_support_stat(group('上', choices[:2]), stat, 0), choices[2]]
        elif title.endswith('2人で行くこの花道'):
            choices = [mark_support_stat(group('自动结果', choices), stat, 1)]
        elif title.endswith('すげー娘はすげーし'):
            choices = [mark_support_stat(group('自动结果', choices), stat, 0)]
        elif title.endswith('素敵な♪レース日和'):
            # Game8 的两种冲突候选仅存证，不能参与本次 GameWith 二元抽样。
            item['source_disagreements'] = copy.deepcopy(choices[2:])
            choices = [mark_support_stat(group('自动结果', choices[:2]), stat, 0)]
        if any(choice.get('rate_model') == 'support_stat' for choice in choices):
            item['note'] += ' 练习假设：按卡片类型对应属性抽取较好结果，G到D+约32%，C到C+约53%，B到B+约71%，A到A+约76%；1000以上沿用76%为外推。样本来自特定特别周事件，推广到此卡和此事件尚未经验证，不是官方公式。'
            item['rate_source'] = SUPPORT_RATE_SOURCE
    if title == '歴史を食せ！':
        challenge = group('よーし乗った！', choices[1:])
        attach_community_weights(challenge, [0.9, 0.1])
        choices = [choices[0], challenge]
        item['note'] = '第一项固定；第二项按90%成功、10%失败抽样。通用大吃事件10%发胖外推到角色特殊失败分支，角色专页未列概率；适用未知，不是官方公布值。'
        item['rate_source'] = RATE_SOURCE
    elif title == '塔可训练后事件：心情是否提升？':
        result = group('自动结果', choices)
        attach_community_weights(result, [0.08, 0.92])
        result['rate_model'] = 'friend_extrapolation'
        item['rate_source'] = RATE_SOURCE
        choices = [result]
    elif title.startswith('第') and title.endswith('次评价后嘉宾是否加入？'):
        choices = [group('自动结果', choices)]
    elif title in ('圣诞事件时间存在来源冲突', '无人岛结局来源冲突：请选择规则', '情人节：粉丝条件是否满足？', '粉丝感谢祭：条件是否满足？', '圣诞：粉丝条件是否满足？') and item.get('kind') != 'scenario_ending_conflict':
        choices = [group('条件或来源未知', choices, 'unknown')]
    item.update(choices=choices, automatic=len(choices) == 1, _classified=True)
    item['classification'] = 'automatic' if item['automatic'] else 'player_choice'
    return item
