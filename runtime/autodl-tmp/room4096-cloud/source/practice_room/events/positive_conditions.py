"""Current v4 local practice rule for recognized beneficial conditions."""

PROBABILITY = 0.10
TICKET_COUNT = 1_000_000
BASIS = 'user_positive_condition_practice'
NOTE = '本地练习：选定含正面状态的选项后，指定状态有10%机会；其他效果按其原规则结算。台服实际概率未知。'

# Recognized game conditions only. Do not infer a condition from a skill name,
# event title, or a descriptive translation.
_IDENTITIES = {
    '练习上手': '练习上手', '练习上手○': '练习上手', '练习上手◯': '练习上手',
    '練習上手': '练习上手', '練習上手○': '练习上手', '練習上手◯': '练习上手',
    '练习上手◎': '练习上手◎', '練習上手◎': '练习上手◎',
    '切れ者': '切れ者',
    '聪明伶俐': '切れ者', '聰明伶俐': '切れ者',
    '天赋异禀': '切れ者', '天賦異稟': '切れ者',
    '幸运体质': '幸运体质', '幸運体質': '幸运体质', '幸運體質': '幸运体质',
    '爱娇': '爱娇', '愛嬌○': '爱娇', '愛嬌◯': '爱娇',
}


def identity(name):
    return _IDENTITIES.get(name) if isinstance(name, str) else None


def candidate(spec):
    return spec.get('name') if isinstance(spec, dict) else spec


def draw(rng):
    return rng.randrange(TICKET_COUNT) < round(PROBABILITY * TICKET_COUNT)


def preweighted(choice):
    """States already assigned exactly 10% by the enclosing outcome draw."""
    rows = choice.get('outcomes', ())
    if choice.get('outcome_kind') != 'random' or not rows or any(not isinstance(row, dict) for row in rows):
        return ()
    weights = [row.get('probability') for row in rows]
    if (any(type(weight) not in (int, float) or not 0 <= weight <= 1 for weight in weights)
            or abs(sum(weights) - 1) > 1e-6):
        return ()
    totals = {}
    for row, weight in zip(rows, weights):
        effect = row.get('effect')
        name = identity(effect.get('condition')) if isinstance(effect, dict) else None
        if name:
            totals[name] = totals.get(name, 0) + round(weight * TICKET_COUNT)
    return tuple(name for name, tickets in totals.items() if tickets == round(PROBABILITY * TICKET_COUNT))
