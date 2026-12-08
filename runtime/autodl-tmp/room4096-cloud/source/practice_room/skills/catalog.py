"""Skill identities, prerequisite chains, and offline quotes."""


def build_registry(prices, *, skill_id, verified_predecessors, connected):
    """Build the TW purchase catalog, including when called with an older price map."""
    from practice_room.tw_data import get_tw_data
    data = get_tw_data()
    return {
        str(sid): dict(base_pt=cost, prerequisite=str(data.predecessors[sid])
                       if sid in data.predecessors else None, sources=['TW single_mode_skill_need_point'])
        for sid, cost in data.positive_costs.items()
    }


def ancestors(key, registry):
    """Resolve an old shop spelling or numeric ID against the TW prerequisite chain."""
    from practice_room.tw_data import get_tw_data
    data = get_tw_data()
    sid = data.resolve_skill(key)
    while sid in data.predecessors:
        sid = data.predecessors[sid]
        yield str(sid)


def quote_shop(*, hints, skills, conditions, unlocked, history, inherited_hints,
               inherited_learned, conflicts, registry, inherited_fixed, inherited_prices,
               skill_id, skill_ancestors, evolution_index, evolution_rules):
    from practice_room.tw_data import get_tw_data
    data = get_tw_data()
    offered, levels, aliases, implied = {}, {}, {}, {}
    inherited_ids = {data.resolve_skill(n, inherited=True) for n in inherited_learned}
    blocked = {data.resolve_skill(n, inherited=True) for n in conflicts}
    learned = {data.resolve_skill(n) for n in skills} | inherited_ids
    # A learned higher tier also prevents repurchasing a lower tier from an old save.
    for sid in tuple(learned):
        learned.update(int(pre) for pre in ancestors(str(sid), registry))
    targets = set(evolution_rules)
    records = history.get('records') if isinstance(history, dict) else None
    records = records if isinstance(records, list) else ()
    consumed = {r.get('target_id') for r in records if isinstance(r, dict)}
    for target in targets.intersection(consumed | {str(sid) for sid in learned}):
        orig = evolution_rules[target].original_id
        blocked.add(int(orig))
        blocked.update(int(pre) for pre in ancestors(orig, registry))
    def tip_key(sid):
        raw = data.skill_by_id[sid]['source']['skill_data']
        return raw['group_id'], raw['rarity']
    for name, level in hints.items():
        sid = data.resolve_skill(name, inherited=name in inherited_hints)
        if sid is None or name in conflicts or type(level) is not int or level <= 0:
            continue
        offered[sid] = False
        aliases.setdefault(sid, []).append(name)
        group = tip_key(sid)
        levels[group] = max(levels.get(group, 0), level)
    for item in unlocked:
        sid = data.resolve_skill(item.get('skill_id', item['name']))
        if sid is not None:
            offered[sid] = True
    for sid in tuple(offered):
        child = sid
        for parent in ancestors(str(sid), registry):
            pre = int(parent)
            if pre not in offered:
                offered[pre] = False
                implied[pre] = str(child)
            child = pre
    conditions = set(conditions)
    discount = 10 if conditions.intersection({7, '切れ者', '天賦異稟'}) else (
        4 if conditions.intersection({40, '勉強家'}) else 0)
    rows = []
    for sid, unlocked_here in offered.items():
        if sid in blocked or str(sid) in targets:
            continue
        row = data.skill_by_id[sid]
        base = row['need_skill_point']
        hint = levels.get(tip_key(sid), 0)
        cost = None
        if sid in data.positive_costs:
            percent = {1:10, 2:20, 3:30, 4:35, 5:40}.get(hint, 0)
            cost = base * (100 - percent - discount) // 100
        parent = data.predecessors.get(sid)
        rows.append(dict(name=str(sid), skill_id=sid, name_zh_tw=row['name_zh_tw'],
                         aliases=aliases.get(sid, []), hint=hint, base=base, cost=cost,
                         inherited_factor=any(n in inherited_hints for n in aliases.get(sid, ())),
                         price_status='known' if cost is not None else
                                      'unknown' if base is None else 'invalid',
                         learned=sid in learned, prerequisite=str(parent) if parent else None,
                         prerequisite_met=parent is None or parent in learned,
                         implied_by=implied.get(sid), awakening_assumption=unlocked_here,
                         sources=['TW single_mode_skill_need_point'], source_note=''))
    return rows


def purchase_quote(rows, key, *, points, done, pending_events, turn_in_progress):
    """Return the exact row eligible for one debit, or reject without a write."""
    from practice_room.tw_data import get_tw_data
    data = get_tw_data()
    entry = next((row for row in rows if row['name'] == key), None)
    if entry is None and rows and 'skill_id' in rows[0]:
        sid = data.resolve_skill(key)
        if sid is not None:
            entry = next((row for row in rows if row['skill_id'] == sid), None)
        else:
            # Legacy green-factor callers retain provenance under their original spelling.
            inherited_id = data.resolve_skill(key, inherited=True)
            entry = next((row for row in rows if row['skill_id'] == inherited_id
                          and key in row['aliases'] and row.get('inherited_factor')), None)
    base = data.positive_costs.get(entry.get('skill_id')) if entry else None
    if (done or pending_events or turn_in_progress or entry is None or base is None
            or entry['base'] != base or type(entry['cost']) is not int or not 0 < entry['cost'] <= base
            or entry['learned'] or not entry['prerequisite_met'] or points < entry['cost']):
        raise ValueError('技能不可购买、已学会、点数不足或本局已结束。' +
                         ('请先处理待处理事件。' if pending_events else ''))
    return entry
