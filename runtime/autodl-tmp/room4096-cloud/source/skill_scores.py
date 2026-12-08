"""Signed Taiwan master skill grades for the offline practice score."""
from skill_prices import tw_skill_id
from practice_room.tw_data import get_tw_data


# The engine imports these spellings for the two historical evolution families.
_FAMILIES = (
    (('200512', '尾段加速', '末脚'), ('200511', '全心全力', '全身全霊'),
     ('411041', '撼動大地的疾馳', '撼动大地的疾驰', '大地を揺るがす疾走')),
    (('202722', '堅毅之心', '坚毅之心', '折れない心'), ('202721', '永不放棄', '永不放弃', 'ネバーギブアップ'),
     ('411031', '不屈的求生精神', '不屈のサバイバル魂')),
)
_G15_IDENTITIES = {name: (family, tier) for family, tiers in enumerate(_FAMILIES)
                   for tier, aliases in enumerate(tiers) for name in aliases}


def unique_skill_score(stars, level):
    """Fixed Chrono unique grade. The finished-race exporter also validates levels here."""
    if type(stars) is not int or type(level) is not int or not 1 <= stars <= 5:
        return None
    if not 1 <= level <= (5 if stars <= 2 else 6):
        return None
    return get_tw_data().skill_by_id[tw_skill_id('Weaving History')]['grade_value']


def score_skills(names, aptitudes=None):
    """Score each distinct learned ID once using its signed TW master grade."""
    data = get_tw_data()
    counted, details, unknown = {}, {}, []
    for name in names:
        sid = tw_skill_id(name)
        key = str(sid) if sid is not None else str(name)
        if key in details:
            details[key]['raw_members'].append(name)
            continue
        value = data.skill_by_id[sid]['grade_value'] if sid is not None else None
        if value is None:
            unknown.append(key)
        else:
            counted[key] = value
        details[key] = dict(value=value, status='tw_master_grade' if value is not None else 'unknown_id',
                            sources=['TW skill_data.grade_value'] if value is not None else [],
                            chain=key if value is not None else None, members=[key], raw_members=[name])
    return dict(known_subtotal=sum(counted.values()), unknown_skills=unknown,
                missing_aptitudes={}, counted=counted, details=details, chain_conflicts={},
                raw_members_complete=True, complete=not unknown, fully_verified=False)


def skill_increment(learned, candidate, aptitudes=None):
    """Estimate gain for adding a skill; None if either input is unresolved."""
    learned = tuple(learned)
    before = score_skills(learned, aptitudes)
    after = score_skills([*learned, candidate], aptitudes)
    if not before['complete'] or not after['complete']:
        return None
    return after['known_subtotal'] - before['known_subtotal']



# The purchase advisor binds these function objects in a private namespace.
# Both historical portfolio entry points use exactly the same TW calculation.
_g15_base_score_skills = score_skills
_evolution_base_score = score_skills


def _g15_valid(family):
    return all(tw_skill_id(aliases[0]) is not None for aliases in _FAMILIES[family])
