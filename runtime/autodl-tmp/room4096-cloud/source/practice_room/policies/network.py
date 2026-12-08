"""Version 3 feature encoding and REINFORCE; no engine or sampling dependency."""
import hashlib
import math
import random

from .observations import (
    LEGACY_CONTENT_VERSION, STORY_CONTENT_VERSION, SKILL_ACTIONS, TURN_ACTIONS, require_legacy_content,
)


FEATURE_VERSION = 3
WEIGHT_NOTICE = '网络特征版本3支持事件候选结果特征；旧版本权重不兼容，请重建网络后重新训练。'
_STAT_CAPS = (1850, 1700, 1700, 1600, 1350)


def stable_text_features(text):
    """固定摘要提供确定性的文本特征；不假定摘要是游戏数值或概率。"""
    if not text:
        return [0.0]*8
    return [(x-127.5)/127.5 for x in hashlib.sha256(text.encode('utf-8')).digest()[:8]]


def _event_base_features(title, choice, index, count):
    e=choice['effect']; hint=e.get('hint',['',0]); stats=e.get('stats',[0]*5)
    if len(stats) != len(_STAT_CAPS):
        raise ValueError('网络特征版本3的事件效果要求五项属性。')
    # 不以属性总和替代五项，也不把不同卡片/事件压成单个布尔值。
    identity=[0.0]*72
    if 'card_event' in e:
        i=e['card_event']
        if type(i) is not int or not 0<=i<8: raise ValueError('卡片事件编号超出网络支持域')
        identity[i]=1.0
    if 'extra_event' in e:
        i=e['extra_event']
        if type(i) is not int or not 0<=i<64: raise ValueError('额外事件编号超出网络支持域')
        identity[8+i]=1.0
    ordinal=(index+1)/(count+1)
    numeric=([1.0]+[v/50 for v in stats]+[e.get('hp',0)/50,e.get('max_hp',0)/10,
        e.get('mood',0)/3,e.get('pt',0)/100,e.get('bond',0)/20,e.get('card_bond',0)/20,
        hint[1]/5,e.get('boost',0)/100,e.get('pioneer',0)/100,e.get('guests',0)/3,
        e.get('unique_gain',0),e.get('christmas_turn',0)/72,float(bool(e.get('unlock'))),
        float('unlock_occurs' in e),float(bool(e.get('unlock_occurs'))),
        float('guests' in e),float('random_stats' in e),float('random_condition' in e),
        float(bool(e.get('clear_known_bad'))),ordinal])
    return (numeric+identity+stable_text_features(hint[0])+
            stable_text_features(str(e.get('condition','')))+stable_text_features(choice.get('label',''))+
            [v*ordinal for v in stable_text_features(title)])


def event_features(title, choice, index, count):
    # 外层效果按引擎规则先复制，分支字段再覆盖；未知来源只编码候选范围，
    # random 的均值仅对应练习引擎的均匀采样假设，不是真实概率或收益。
    base = _event_base_features(title, choice, index, count)
    outcomes = choice.get('outcomes', [])
    kind = choice.get('outcome_kind') if outcomes else None
    vectors = []
    for outcome in outcomes:
        effect = dict(choice['effect'])
        effect.update(outcome.get('effect', {}))
        vectors.append(_event_base_features(title, {'effect': effect, 'label': choice.get('label', '')}, index, count))
    zero = [0.0] * len(base)
    if vectors:
        lower = [min(column) for column in zip(*vectors)]
        upper = [max(column) for column in zip(*vectors)]
        simulated_mean = ([sum(column) / len(vectors) for column in zip(*vectors)]
                          if kind == 'random' else zero)
    else:
        lower, upper, simulated_mean = zero, zero, zero
    return (base + [float(bool(vectors)), float(kind == 'random'),
                    float(bool(vectors) and kind != 'random'), float(len(vectors))]
            + lower + upper + simulated_mean)


EVENT_FEATURE_SIZE=len(event_features('',{'effect':{},'label':''},0,1))


def encode_turn(observation):
    require_legacy_content(observation.content_version)
    return _encode_visible_turn(observation, allow_cardless=True)


def _encode_visible_turn(observation, *, allow_cardless):
    # Preserve v3's six ordered bond slots and the old cardless test mode
    # (18 values, no padding; the existing forward zip leaves six weights idle).
    if (len(observation.display_stats) != len(_STAT_CAPS)
            or len(observation.facilities) != 6
            or len(observation.bonds) not in ((0, 6) if allow_cardless else (6,))):
        if allow_cardless:
            raise ValueError('网络特征版本3要求五项属性、六个设施和六个固定顺序卡槽（或旧无卡模式）。')
        raise ValueError('网络特征版本4要求五项属性、六个设施和六个固定顺序卡槽。')
    goal = observation.next_goal
    if goal is None:
        if not observation.in_ura:
            raise ValueError('当前状态缺少下一目标，且不在URA阶段。')
        goal_features = [-1.0, 0.0, 0.0, 0.0]
    else:
        goal_requirement = 0.0 if goal.max_rank is None else goal.max_rank / 18
        goal_features = [(goal.turn-observation.turn)/72, goal.distance/3000,
                         goal_requirement, float(observation.is_goal_turn)]
    return ([observation.turn/72, observation.hp/observation.max_hp, (observation.mood-3)/2]
            + [n/c for n,c in zip(observation.display_stats, _STAT_CAPS)]
            + [b/100 for b in observation.bonds]
            + [lv/5 for lv in observation.facilities]
            + goal_features)


class NetworkPolicy:
    """回合动作网络，以及事件、技能的可训练线性选择头。"""
    # Old v3 objects and pickles have no instance content metadata.
    content_version = LEGACY_CONTENT_VERSION

    def __init__(self, seed=123):
        rng = random.Random(seed)
        self.feature_version = FEATURE_VERSION
        self.inputs, self.hidden, self.outputs = 24, 12, 10
        self.w1 = [[rng.gauss(0,.16) for _ in range(self.inputs)] for _ in range(self.hidden)]
        self.b1 = [0.0]*self.hidden
        self.w2 = [[rng.gauss(0,.12) for _ in range(self.hidden)] for _ in range(self.outputs)]
        self.b2 = [0.0]*self.outputs
        self.choice_weights = [rng.gauss(0,.1) for _ in range(EVENT_FEATURE_SIZE)]
        self.skill_weights = [rng.gauss(0,.1) for _ in range(6)]

    def _check_version(self):
        if getattr(self, 'feature_version', None) != FEATURE_VERSION:
            raise ValueError(WEIGHT_NOTICE)
        require_legacy_content(self.content_version)

    def _check_observation(self, observation):
        self._check_version()
        require_legacy_content(observation.content_version)

    @staticmethod
    def _linear_probabilities(vectors, weights):
        logits=[sum(a*b for a,b in zip(x,weights)) for x in vectors]
        top=max(logits); ex=[math.exp(x-top) for x in logits]; total=sum(ex)
        return [x/total for x in ex]

    def event_distribution(self, observation):
        self._check_observation(observation)
        actions = observation.legal_actions
        if not actions:
            raise ValueError('当前事件没有合法选项。')
        vectors = []
        for i in actions:
            choice = observation.choices[i]
            vectors.append(event_features(observation.title, {
                'effect': choice.effect, 'label': choice.label, 'outcome_kind': choice.outcome_kind,
                'outcomes': [{'effect': effect} for effect in choice.candidate_effects],
            }, i, len(actions)))
        return vectors, self._linear_probabilities(vectors, self.choice_weights)

    def skill_distribution(self, observation):
        self._check_observation(observation)
        if observation.legal_actions != SKILL_ACTIONS:
            raise ValueError('网络特征版本3的技能动作仅支持跳过、购买同一合法报价。')
        vector = [1, observation.cost/300, observation.skill_pt/1000, observation.hint/5,
                  float(observation.has_prerequisite), observation.turn/72]
        vectors = [[0.0]*6, vector]
        return vectors, self._linear_probabilities(vectors, self.skill_weights)

    def action_distribution(self, observation):
        self._check_observation(observation)
        legal = observation.legal_actions
        if any(type(action) is not int or action not in TURN_ACTIONS for action in legal):
            raise ValueError('网络特征版本3不支持当前回合动作编码。')
        x = encode_turn(observation)
        h, probs = self.forward(x, legal)
        return x, h, probs

    def forward(self, x, legal):
        self._check_version()
        if not legal:
            raise ValueError('当前事件或阶段锁定，不能选择回合动作。')
        h = [math.tanh(sum(w*v for w,v in zip(row,x))+b) for row,b in zip(self.w1,self.b1)]
        logits = [sum(w*v for w,v in zip(row,h))+b for row,b in zip(self.w2,self.b2)]
        top = max(logits[i] for i in legal)
        e = [math.exp(logits[i]-top) if i in legal else 0.0 for i in range(self.outputs)]
        total = sum(e)
        return h,[n/total for n in e]

    def update(self, trajectory, advantage, rate=.07):
        # REINFORCE: ∇ log π(a|s) * (终局分 - 动作无关的历史均值基线)。
        # 在整局旧参数上累加梯度，之后一次更新，避免局内参数变化。
        d1 = [[0.0]*self.inputs for _ in range(self.hidden)]
        db1,db2 = [0.0]*self.hidden,[0.0]*self.outputs
        d2 = [[0.0]*self.hidden for _ in range(self.outputs)]
        extra={'event':[0.0]*EVENT_FEATURE_SIZE,'skill':[0.0]*6}
        for record in trajectory:
            if isinstance(record[0],str):
                kind,vectors,p,a=record
                for i,x in enumerate(vectors):
                    for j,v in enumerate(x):
                        extra[kind][j]+=(float(i==a)-p[i])*advantage*v
                continue
            x,h,p,a=record
            delta = [(float(i==a)-p[i])*advantage for i in range(self.outputs)]
            for i in range(self.outputs):
                db2[i] += delta[i]
                for j in range(self.hidden):
                    d2[i][j] += delta[i]*h[j]
            for j in range(self.hidden):
                dh = sum(self.w2[i][j]*delta[i] for i in range(self.outputs))*(1-h[j]*h[j])
                db1[j] += dh
                for k in range(self.inputs):
                    d1[j][k] += dh*x[k]
        scale = rate/math.sqrt(max(1,len(trajectory)))
        clip = lambda x: max(-5.0,min(5.0,x))
        for key,weights in [('event',self.choice_weights),('skill',self.skill_weights)]:
            for j in range(len(weights)):
                weights[j]+=scale*clip(extra[key][j])
        for i in range(self.outputs):
            self.b2[i] += scale*clip(db2[i])
            for j in range(self.hidden):
                self.w2[i][j] += scale*clip(d2[i][j])
        for j in range(self.hidden):
            self.b1[j] += scale*clip(db1[j])
            for k in range(self.inputs):
                self.w1[j][k] += scale*clip(d1[j][k])


class StoryNetworkPolicy(NetworkPolicy):
    """V4 story model: newly initialized weights, distinct observation contract."""
    content_version = STORY_CONTENT_VERSION

    def __init__(self, seed=123):
        super().__init__(seed)
        self.feature_version = 4

    def _check_version(self):
        if type(self.feature_version) is not int or self.feature_version != 4 or self.content_version != STORY_CONTENT_VERSION:
            raise ValueError('不支持的剧情网络版本。')

    def _check_observation(self, observation):
        self._check_version()
        if observation.content_version != STORY_CONTENT_VERSION:
            raise ValueError('网络特征版本4的观察内容不匹配。')

    def action_distribution(self, observation):
        self._check_observation(observation)
        legal = observation.legal_actions
        if any(type(action) is not int or action not in TURN_ACTIONS for action in legal):
            raise ValueError('网络特征版本4不支持当前回合动作编码。')
        x = _encode_visible_turn(observation, allow_cardless=False)
        h, probs = self.forward(x, legal)
        return x, h, probs


class RulesNetworkPolicy(StoryNetworkPolicy):
    """New v5 weights and observation domain; no v3/v4 weights are loaded."""
    from .observations import RULES_CONTENT_VERSION as content_version

    def __init__(self, seed=123):
        super().__init__('rules-v5:' + str(seed))
        self.feature_version = 5

    def _check_version(self):
        from .observations import RULES_CONTENT_VERSION
        if type(self.feature_version) is not int or self.feature_version != 5 or self.content_version != RULES_CONTENT_VERSION:
            raise ValueError('unsupported rules network version')

    def _check_observation(self, observation):
        self._check_version()
        if observation.content_version != self.content_version:
            raise ValueError('v5 observation content mismatch')
