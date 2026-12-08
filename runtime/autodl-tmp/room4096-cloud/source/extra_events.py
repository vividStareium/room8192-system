"""公开社区离线资料；部分事件已接入练习引擎，不代表无人岛台服已验证。

choices 使用 events.py 的 {label, effect} 形状；stats 顺序为速、耐、力、根、智。
概率 None 表示未知，不代表零或均匀；练习引擎使用的抽样为近似假设。
随机属性可按种子作均匀练习抽样。正面状态按所绑定的练习行为结算；真实概率未知。
未支持的效果字段会拒绝处理，不代表完整事件、触发条件或规则均已实现。
支援卡效果为来源基础值，事件加成未计；card_index 对应 events.CARD_CHAINS。
"""
import copy

def option(label, **effect):
    return dict(label=label, effect=effect)

def record(title, choices, source, *, category, card_index=None, trigger=None, note=''):
    return dict(title=title, choices=choices, source=source, category=category,
                card_index=card_index, trigger=trigger, probability=None, note=note)

CHRONO = 'https://gamewith.jp/uma-musume/article/show/502422'
BWIKI_CHRONO = 'https://wiki.biligame.com/umamusume/【璀璨的編篡者】時代創世'
BWIKI_TUCKER = 'https://wiki.biligame.com/umamusume/【本能有在咆哮嗎！？】塔可拜茵'
TUCKER_GUIDANCE = 'https://wiki.biligame.com/umamusume/道を指し、導く者'
TUCKER_VIP = 'https://wikiwiki.jp/vip_umamusu/タッカーブライン【本能は吼えているか！？】'
CARD_SOURCES = (
    'https://gamewith.jp/uma-musume/article/show/266299',
    'https://gamewith.jp/uma-musume/article/show/316746',
    'https://gamewith.jp/uma-musume/article/show/302466',
    'https://xn--gck1f423k.xn--1bvt37a.tools/supports/20038/event',
    'https://gamewith.jp/uma-musume/article/show/257451',
)

# 独立事件页逐项与本表对照；卡片日服及繁中译名不同，索引不因此改变。
BWIKI_NORMAL_EVENTS = {
    'あぁ、友情': '北部玄驹/あぁ、友情',
    'あぁ、故郷': '北部玄驹/あぁ、故郷',
    'スマホって時間泥棒じゃん？': '东瀛佐敦/スマホって時間泥棒じゃん？',
    'レビューって半分賭けじゃん？': '东瀛佐敦/レビューって半分賭けじゃん？',
    '生徒会役員！': '成田白仁/生徒会役員！',
    '孤狼': '成田白仁/孤狼',
    '教えてやろうか？': '天狼星象征/教えてやろうか？',
    '助けてやろうか？': '天狼星象征/助けてやろうか？',
    'ときめきシューズ': '美妙姿势/ときめきシューズ',
    '思い出クローバー': '美妙姿势/思い出クローバー',
}

def card(index, title, choices):
    source = CARD_SOURCES[index] + ' | https://wiki.biligame.com/umamusume/' + BWIKI_NORMAL_EVENTS[title]
    return record(title, choices, source, category='支援卡普通事件',
                  card_index=index, note='基础值；发生概率、完整触发条件及无人岛加成未核实。')

CARD_NORMAL = [
 card(0, 'あぁ、友情', [option('すごく力強かったぞ！', mood=1, stats=[0,0,5,0,0], card_bond=5), option('本番に備えるだけだな！', hp=10, card_bond=5)]),
 card(0, 'あぁ、故郷', [option('質のよいシューズがいいかも', stats=[5,0,10,0,0], card_bond=5), option('トレーニング教本がよさそう', condition='練習上手◯', card_bond=5)]),
 card(1, 'スマホって時間泥棒じゃん？', [option('まずは1本タイムを計ってみる', mood=1, stats=[5,0,0,0,0], card_bond=5), option('いつもと違う場所でジョギング', stats=[0,10,0,0,0], card_bond=5)]),
 card(1, 'レビューって半分賭けじゃん？', [option('走らない日だけつけるとか', hp=10, mood=1, card_bond=5), option('別の活用法を探す', hint=['ラッキーセブン',1], card_bond=5)]),
 card(2, '生徒会役員！', [option('手伝おうか？', mood=1, stats=[5,0,0,0,0], card_bond=5), option('体力が付きそうだ', max_hp=4, card_bond=5)]),
 card(2, '孤狼', [option('無理しないようにな', stats=[3,3,3,0,0], card_bond=5), option('1人で走りたかったんだな', hint=['一匹狼',1], card_bond=5)]),
 card(3, '教えてやろうか？', [option('自力で頑張る', hp=-5, stats=[0,20,0,0,0], card_bond=5), option('教えてもらう', stats=[0,0,0,0,10], card_bond=5)]),
 card(3, '助けてやろうか？', [option('お願いします、返してください！', stats=[0,0,0,0,5], hint=['かく乱',1], card_bond=5), option('懇願はしない', pt=15, card_bond=5)]),
 card(4, 'ときめきシューズ', [option('軽くて速く走れそうなシューズ', stats=[5,0,0,0,0], pt=10, card_bond=5), option('重いけど鍛えられそうなシューズ', hp=-10, stats=[0,5,0,0,0], pt=20, card_bond=5)]),
 card(4, '思い出クローバー', [option('最終コーナー', hint=['コーナー巧者◯',1], card_bond=5), option('ラストの直線', stats=[0,0,0,15,0], card_bond=5)]),
]

def character(title, choices, category='角色随机事件', note='发生概率和完整条件未核实。'):
    return record(title, choices, CHRONO + ' | ' + BWIKI_CHRONO, category=category,
                  note=note + ' 繁中角色页提供事件目录；未逐项展开核对的效果仍以GameWith为来源。')

CHARACTER_EVENTS = [
 character('ダンスレッスン', [option('それでも過去に学べることはありそうだよ', stats=[0,0,0,0,10]), option('自分なりに作ればいいんじゃない？', stats=[0,0,10,0,0])]),
 character('そして歴史を創る一瞬を', [option('今日買いに行く時間作ろうか？', stats=[0,0,0,10,0]), option('買うまでのワクワクも楽しいよな', stats=[10,0,0,0,0])]),
 character('ライター×ライター', [option('褒めたりないくらいだけど……', stats=[0,10,0,0,0]), option('ペンネーム使ってるくらいだもんな', stats=[0,0,10,0,0])]),
 character('クロ⇛シロクロニクル', [option('その時は服も白くしよう', stats=[0,0,5,0,10]), option('色が変わるの楽しみだな', hint=['スタミナキープ',1])]),
 character('歴史を食せ！', [option('さすがに食べすぎじゃない？', hp=10, pt=5), option('接受挑战·成功', hp=30, pt=10), option('接受挑战·失败', hp=30, pt=10, stats=[-5,0,5,0,0], condition='太り気味')], note='繁中角色页展开“大口吃下歷史！”可见两个选项和成功/失败效果，未列概率。练习引擎90%/10%是通用大吃事件的外推假设，不是该角色事件的已验证概率。'),
 character('大いなる一歩', [option('きっと素晴らしい記事になるぞ！', stats=[0,0,20,0,0]), option('譲れない想いがあったからこそ、だな', stats=[0,0,0,20,0])], '胜负服事件'),
 character('楚々たるも、ときどき熱烈に', [option('クロノがしっかり者だからこそ、だな', stats=[0,0,0,0,20]), option('みんなとの神社、楽しかった？', stats=[0,20,0,0,0])], '胜负服事件'),
 character('ファインダーを覗いて', [option('その写真、見てみたいな', stats=[0,0,0,20,0], random_condition='切れ者'), option('まるでカメラ同好会みたいだな', stats=[20,0,0,0,0], random_condition='切れ者')], '胜负服事件', '两个选项都可能获得敏锐，但社区只说很低，没有数字。没有数字就不发放，也不按五五开代替。'),
 character('【号外】衝撃の事実発覚！', [option('他にどこか寄りたい場所ある？', stats=[0,0,10,0,0]), option('焦らなくていいよ', stats=[0,10,0,0,0])], '角色外出'),
 character('【続報】レーストーク禁止チャレンジ！', [option('……疲れちゃったかな？', stats=[0,0,0,10,0]), option('『いろいろ動物レース』面白かったな', stats=[10,0,0,0,0])], '角色外出'),
 character('【特報】衝撃の事実発覚！', [option('ウサギとカメの動くボールペン', stats=[10,0,0,0,0]), option('オシャレな缶のお菓子', stats=[0,10,0,0,0]), option('お揃いではなく記念撮影をする', stats=[0,0,0,0,10])], '角色外出'),
 character('おいでよ、東京レース場', [option('クロノはレース場が大好きなんだな', stats=[0,10,0,0,0]), option('他のレース場も案内してあげたいな', stats=[0,0,0,0,10])], '角色外出'),
 character('てのひらに歴史を', [option('ああ、一生懸命調べてみるよ！', stats=[0,0,0,10,0]), option('俺にとって君はレース史の先生だな', stats=[0,0,0,0,10])], '角色外出'),
 character('名指導', [option('选择なし', stats=[0,0,0,0,10], random_condition='練習上手◯')], note='智力+10是固定的。练习上手没有查到社区数字，所以不额外发放，也不按五五开代替。'),
 character('あの鉛筆が……', [option('选择なし', mood=-1)]),
 character('踏んだり蹴ったり？', [option('选择なし', hp=-10, mood=-1)]),
 character('私の本命だけ……', [option('选择なし', stats=[0,-5,0,0,0], mood=-1)]),
 character('『徒然、歴史語り』~偉大な先達編~', [option('选择なし', stats=[0,0,5,0,0], hint=['逸る足取り',1])], note='基础模板为1月至6月的社区参考；7月至12月候选为耐力+5、己を信じて提示+1。练习引擎按发生回合分派；日期不足时保留unknown。真实概率及无人岛台服适用性未知。'),
 # 追加在末尾，保持现有 CARD_NORMAL + CHARACTER_EVENTS 数字事件ID稳定。
 # 当前练习房固定六卡，category 利用引擎现有六卡门，bond 写入友人位5。
 record('道を指し、導く者', [
     option('俺もタッカーさんと同じレベルを目指します', stats=[0,13,0,13,0], bond=5),
     option('ウマ娘の未来を守るのは、俺だ！', hp=16, stats=[0,0,6,0,0], bond=5),
 ], TUCKER_GUIDANCE + ' | ' + BWIKI_TUCKER + ' | ' + TUCKER_VIP,
     category='支援卡普通事件', trigger='普通随机事件；实际时序、次数及概率未知',
     note='满凸参考：耐力意志+13或体力+16力量+6，塔可羁绊+5。BWiki列10~13、10~16、5~6；'
          '练习房固定六卡满凸。引擎普通随机池40%、候选等权及每局一次均为假设，不是真实概率；无人岛台服未实测。'),
]

# 单独保存繁中卡页中尚未完整接入的友人事件。它不是事件池，不发奖励；
# 原页“出行1”为解锁，正式五次外出对应原页出行2..6。区间包括卡等级相关加成，
# 无法由端点推断所有中间等级/取整，更不能将跨版本资料当作台服实测。
_TUCKER_BWIKI_REFERENCE = [
    dict(title='指引道路的指導者', category='支援角色通用', trigger='普通支援事件，具体前置未知',
         choices=['耐力+10~13、意志+10~13、羁绊+5', '体力+10~16、力量+5~6、羁绊+5']),
    dict(title='無人島啟程，通往未來', category='支援角色通用', trigger='具体前置和时序未知',
         choices=['体力上限+4、心情+1、速度耐力力量各+5~6、羁绊+10']),
    dict(title='與塔可拜茵之間的情誼．前往大祕境', category='固定事件', trigger='经典级1月前半；已开放外出',
         choices=['体力+15~24、心情+1、速度+10~13、開端提示+3、羁绊+5']),
    dict(title='因為有你在', category='结局事件', trigger='育成结束、初始目标全达成且五次外出完成',
         choices=['速度耐力意志各+15~19、技能点+50~65']),
    dict(title='本能的訓練', category='支援角色通用', trigger='训练后；完整触发条件未知',
         choices=['大成功：耐力+5~6、心情+1、编成卡得意率+20、羁绊+5',
                  '成功：耐力+5~6、编成卡得意率+20、羁绊+5']),
    dict(title='君のおかげだ', category='结局事件', trigger='育成结束、初始目标全达成但五次外出未完成',
         choices=['速度耐力意志各+10~13、技能点+40~52']),
]


def tucker_bwiki_reference():
    """返回带来源、时序及未知概率的资料副本，不注册、不自动结算。"""
    items = copy.deepcopy(_TUCKER_BWIKI_REFERENCE)
    for item in items:
        vip_only = item['title'] == '君のおかげだ'
        item.update(source=(TUCKER_VIP if vip_only else BWIKI_TUCKER + ' | ' + TUCKER_VIP), probability=None,
                    version=('日文社区资料；非台服无人岛实测' if vip_only else 'BWiki繁中卡面；页面非台服无人岛实测'),
                    note='页面为效果区间；卡等级、事件加成和适用时序需单独核定。')
    return items


# 三项候选由练习引擎消费；后两项使用独立练习队列。
# 数据源是日文社区独立角色资料，BWiki 角色页目录未在本次读取中展开。
CHRONO_RANDOM_REFERENCE_SOURCE = 'https://wikiwiki.jp/vip_umamusu/クロノジェネシス【陸離の編纂者】'
_CHRONO_RANDOM_REFERENCES = [
    dict(title='『徒然、歴史語り』~偉大な先達編~',
         variants=[dict(when='1月前半至6月后半', effect=dict(stats=[0,0,5,0,0], hint=['逸る足取り',1])),
                   dict(when='7月前半至12月后半', effect=dict(stats=[0,5,0,0,0], hint=['己を信じて',1]))],
         blocker='练习引擎按发生回合分派上下半年；日期不足保留unknown。真实概率和无人岛台服适用性仍需核对。'),
    dict(title='七つの塚を経て、繋がる',
         variants=[dict(when='共同效果', effect=dict(mood=2, stats=[5,5,5,5,5], pt=30)),
                   dict(when='可能追加', effect=dict(condition='切れ者'))],
         blocker='真实状态概率及完整触发条件未知；当前 v4 对切れ者使用用户设定的10%练习概率，照发共同效果。'),
    dict(title='逃せない歴史のひと欠片',
         variants=[dict(when='结果一', effect=dict(mood=-1, stats=[0,0,0,-5,0], hp=15)),
                   dict(when='结果二', effect=dict(stats=[0,0,0,-5,0], hp=15, condition='なまけ癖'))],
         blocker='已作练习接线；无选项随机结果的概率及完整触发条件未知。'),
]


def chrono_random_references():
    """返回资料副本；这些候选已由练习引擎消费。此函数不抽样或结算。"""
    result = copy.deepcopy(_CHRONO_RANDOM_REFERENCES)
    for item in result:
        item.update(source=CHRONO_RANDOM_REFERENCE_SOURCE, probability=None,
                    note='日文社区资料，尚非繁中台服无人岛实测；触发条件及真实概率仍需确认。')
    return result

# 既有 events.FIXED 的新年、初詣及合宿选项不重复。日期使用自然日历而非推断 turn。
CALENDAR_EVENTS = [
 record('夏合宿（2年目）終了', [option('選択肢なし', random_stats={'count':3, 'value':5})], CHRONO, category='固定日历', trigger='クラシック級8月後半終了後', note='随机三项属性各+5，在五项里等概率抽取。发生时点按经典级8月后半结束，无人岛适用尚未实测。'),
 record('夏合宿（3年目）終了', [option('選択肢なし', random_stats={'count':3, 'value':5})], CHRONO, category='固定日历', trigger='シニア級8月後半終了後', note='随机三项属性各+5，在五项里等概率抽取。发生时点按资深级8月后半结束，无人岛适用尚未实测。'),
]

# 保留可检索的缺口，不为不确定分支填入默认效果。
NOT_COLLECTED = [
 'もうすぐ「宝塚記念」和もうすぐ「有馬記念」两场观战：用户确认无人岛发生；按GameWith无选项、体力+20与禁止出赛效果和VIP时点，在第36、48回合自动结算一次（practice_reference，非台服实测）；VIP不发生说明仅针对Twinkle Legends。ティアラ事件另按GameWith与Game8效果作练习参考，无人岛是否发生、触发时点、真实概率及繁中台服适用性仍未知。https://gamewith.jp/uma-musume/article/show/502422 https://wikiwiki.jp/vip_umamusu/クロノジェネシス【陸離の編纂者】 https://game8.jp/umamusume/698671 https://gamewith.jp/uma-musume/article/show/575593',
 'お大事に！、無茶は厳禁！：角色页台词未逐字收录。效果和大约概率按全角色共通失败事件接入，不是官方公布值。https://uma-reference.b-cdn.net/guide/percentages-of-events 。',
 '追加の自主トレ：GameWith角色页列前次训练属性与按剧本变化的NPC羁绊；已作练习接线、时点/概率未核；无人岛对应NPC未核实，省略羁绊。https://gamewith.jp/uma-musume/article/show/502422 ；VIP共通事件 https://wikiwiki.jp/vip_umamusu/全育成ウマ娘共通イベント 。',
 '其他无选项剧情及隐藏事件的触发日期、条件或效果仍未逐项确认；GameWith角色事件 https://gamewith.jp/uma-musume/article/show/502422 。目标赛及目录可选赛首名部分奖励已接入练习，名次或赛事身份未知等分支仍未知，加成与取整近似；Game8 https://game8.jp/umamusume/697314 ，无人岛适用性未验证。',
 '情人节及感谢祭：Chrono社区条件分别为粉丝≥60000、粉丝≥70000且理事长绿色≥60；引擎用有限样本粉丝估计及理事长羁绊判定，粉丝缺项时保留unknown。估计不是实测。https://gamewith.jp/uma-musume/article/show/502422 、https://gamewith.jp/uma-musume/article/show/499493 、https://game8.jp/umamusume/379325 。',
 '圣诞：无人岛专页列资深级12月前半，通用Wiki为后半，日期来源冲突未解决。引擎练习选择turn71，依据角色页无条件发技能点+20；粉丝估计完整时按≥120000判定固有升级，不完整则升级unknown。通用Wiki有12万临界例外报告，且成功时是否兼得+20有来源分歧；上述均非台服实测。https://gamewith.jp/uma-musume/article/show/499493 、https://gamewith.jp/uma-musume/article/show/502422 、https://wikiwiki.jp/vip_umamusu/全育成ウマ娘共通イベント 。',
 '随机事件时点及例外未完整接入：VIP育成全般“ランダムイベント” https://wikiwiki.jp/vip_umamusu/%E8%82%B2%E6%88%90%E5%85%A8%E8%88%AC 列行动前、固定事件及合宿一般互斥与例外；独立event_schedule只分类，未接引擎。普通随机池40%及等权是练习假设；角色普通外出事件已另设独立队列，顺序洗牌、与抓娃娃及其他事件共存是练习假设，场景事件特殊排除及台服适用性未知。2023日服调整 https://altema.jp/umamusume/balancetyousei 。',
 'URA第73–78回合已作离线练习模拟；决赛每项属性+10、技能点+80是UAF跨剧本参考，取整近似，无人岛适用性、完整资格及随机事件概率未核，URA随机事件暂不生成。UAF来源 https://wikiwiki.jp/vip_umamusu/U.A.F.%20Ready%20GO%21%20%EF%BD%9E%E3%82%A2%E3%82%B9%E3%83%AA%E3%83%BC%E3%83%88%E3%81%AE%E3%82%AD%E3%83%A9%E3%83%A1%E3%82%AD%EF%BD%9E ；Game8的URA剧本页有更新前后不同资料，不能直接等同无人岛 https://game8.jp/umamusume/423876 。',
 '无人岛终局来源对最终评价或全部评价大成功的条件表述不同，后者待核；冲突保留候选及来源选择，不当作真值。https://wikiwiki.jp/vip_umamusu/無人島へようこそ%20-DESIGN%20YOUR%20ISLAND- 、https://wikiwiki.jp/sppenpen/スキル(速度6) 。',
 '塔可经典级第25回合及结局：当前练习引擎源码已有满凸参考接线；前者检查卡身份与此前已开放外出，后者检查结局资格、目标达成及五次外出，条件不足保留unknown。触发条件、真实概率、岛内加成及台服适用性仍未知，另一个worker验证中，尚未宣称独立验收。https://wikiwiki.jp/vip_umamusu/タッカーブライン【本能は吼えているか！？】 。',
 '角色『徒然、歴史語り』：练习引擎已按发生回合分派半年候选，日期不足保留unknown；触发条件、真实概率和无人岛台服适用性未知。七つの塚を経て、繋がる及逃せない歴史のひと欠片已作练习接线、时点/概率未核，随机分支以种子练习抽样。BWiki角色卡页本次未展开事件目录，不能声称已逐项核对独立页。',
 '随机事件及成功/失败、随机状态、随机属性的真实概率和完整触发条件未核实；现有事件仅部分收录，不能由练习抽样反推台服规则。',
]

# 仅提供剧情资料定义：发生条件及无人岛适用性未核实，禁止加入随机池。
# GameWith 日服角色页面，访问 2026-11-10；数值不是繁中台服实测。
_CHRONO_STORY_REFERENCES = [
    ('ゲート前、夢の絵巻を広げて', dict(stats=[0, 5, 0, 0, 0])),
    ('歴史の帳を裂く綺羅星', dict(stats=[0, 0, 5, 0, 0])),
    ('一票に夢を込めて', dict(stats=[0, 0, 0, 5, 0])),
    ('極めし道は', dict(stats=[0, 0, 0, 10, 0])),
    ('失環', dict(stats=[0, 5, 0, 0, 0])),
    ('最強ティアラ世代', dict(stats=[5, 5, 5, 5, 5], pt=20)),
]


def chrono_story_references():
    """返回未接线的角色剧情效果副本；触发、概率和台服适用性未知。"""
    return [record(title, [option('選択肢なし', **copy.deepcopy(effect))], CHRONO,
                   category='角色剧情参考', trigger=None,
                   note='日服社区角色页效果；触发条件、时点和无人岛繁中版本适用性未知，未加入事件池。')
            for title, effect in _CHRONO_STORY_REFERENCES]
