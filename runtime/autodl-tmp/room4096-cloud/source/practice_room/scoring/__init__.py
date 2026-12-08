"""Practice rating using JP displayed-stat rules and signed TW skill grades."""
from practice_room.tw_data import get_tw_data
from skill_prices import tw_skill_id
from skill_scores import score_skills as tw_skill_grades


def inherited_fixed_score(name, *, fixed, prices, lookup, rows):
    """Look up an explicitly bound inherited skill in the TW master."""
    if name not in fixed:
        return None, []
    sid = tw_skill_id(name, inherited=True)
    if sid is None:
        return None, []
    return get_tw_data().skill_by_id[sid]['grade_value'], ['TW skill_data.grade_value']


def score_breakdown(skills, aptitudes, history, inherited_names, inherited_hints, conflicts, *,
                    unique_stars, unique_initial_level, unique_level_delta, attribute_score, internal_stats=None,
                    skill_id, skill_ancestors, score_skills, unique_skill_score, inherited_fixed_score,
                    evolution_index, rules, bwiki_rows, scenario_identities, inherited_fixed, skill_registry):
    data = get_tw_data()
    uid = tw_skill_id('Weaving History')
    ordinary_names, unique_learned = [], False
    for name in skills:
        sid = tw_skill_id(name, inherited=name in inherited_names)
        if sid == uid and uid is not None:
            unique_learned = True
        else:
            ordinary_names.append(str(sid) if sid is not None else name)
    ordinary = tw_skill_grades(ordinary_names, aptitudes)
    value = data.skill_by_id[uid]['grade_value'] if unique_learned else None
    known_skill = ordinary['known_subtotal'] + (value or 0)
    attribute = attribute_score()
    level = None
    if (type(unique_initial_level) is int and 1 <= unique_initial_level <= 6
            and type(unique_level_delta) is int and unique_level_delta >= 0):
        level = min(6, unique_initial_level + unique_level_delta)
    maximum = data.config['game_mechanics']['rating']['max_rank_score']
    return dict(attribute=attribute, known_skill=known_skill, tw_grade=known_skill, known_total=min(maximum, attribute+known_skill),
                ordinary=ordinary, unique=dict(name='Weaving History', learned=unique_learned,
                stars=unique_stars, initial_level=unique_initial_level, level_delta=unique_level_delta,
                level=level, value=value,
                status='tw_master_grade' if unique_learned else 'not_learned',
                level_multiplier=None))
