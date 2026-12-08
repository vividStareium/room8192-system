"""Read a registered support pack at selection time and adapt its pinned choices."""
import json
import re
from pathlib import Path

PACK_DIR = Path(__file__).with_name('cards')


def load_pack(card_id):
    match = re.fullmatch(r'support-([0-9]+)', card_id) if isinstance(card_id, str) else None
    if match is None:
        return None
    path = PACK_DIR / (match[1] + '.json')
    if not path.is_file():
        return None
    pack = json.loads(path.read_text(encoding='utf-8-sig'))
    if (pack['card_id'] != card_id or type(pack['source_urls']) is not list or not pack['source_urls']
            or not all(isinstance(url, str) and url for url in pack['source_urls'])):
        raise ValueError(f'支援卡事件包身份或来源无效：{card_id}')
    for kind in ('chain', 'random'):
        if not isinstance(pack[kind], list):
            raise ValueError(f'支援卡事件包缺少 {kind}：{card_id}')
        for event in pack[kind]:
            if not event['title'] or not event['choices']:
                raise ValueError(f'支援卡事件缺少标题或选项：{card_id}')
    if not (pack['chain'] or pack['random']):
        raise ValueError(f'支援卡事件包为空：{card_id}')
    return pack


def template(pack, kind, ordinal):
    from practice_room.core.runtime import detached

    entry = pack['chain' if kind == 'pack_chain' else 'random'][ordinal]
    choices = detached(entry['choices'])
    for choice in choices:
        outcomes = choice.get('outcomes', [])
        if 'outcomes' in choice:
            if not outcomes or choice.setdefault('outcome_kind', 'random') != 'random':
                raise ValueError('支援卡随机分支无效。')
            weights = [result.get('probability') for result in outcomes]
            if any(w is not None for w in weights) and (
                    not all(type(w) in (float, int) and 0 <= w <= 1 for w in weights)
                    or abs(sum(weights) - 1) > 1e-6):
                raise ValueError('支援卡随机分支的概率不完整。')
        for result in (choice, *outcomes):
            effect = result['effect']
            if set(effect) - {'stats', 'hp', 'max_hp', 'mood', 'pt', 'card_bond', 'hint',
                              'condition', 'hints', 'random_stats', 'random_condition', 'end_chain'}:
                raise ValueError('支援卡事件含未知效果。')
            if 'end_chain' in effect and (kind != 'pack_chain' or type(effect['end_chain']) is not bool):
                raise ValueError('连续事件中止标志无效。')
            spec = effect.get('random_stats')
            if spec is not None and 'amount' in spec:
                if 'value' in spec:
                    raise ValueError('随机属性增量重复。')
                spec['value'] = spec.pop('amount')
    note = ' '.join(filter(None, (entry.get('note'), pack.get('source_note'),
                                  *pack.get('source_notes', ()), pack.get('source_disagreement'))))
    return dict(title=entry['title'], choices=choices, source=' | '.join(pack['source_urls']), note=note)
