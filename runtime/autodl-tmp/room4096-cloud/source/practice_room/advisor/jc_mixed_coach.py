"""Exact source-contract migration for the frozen Japan Cup and V3 artifacts."""
from hashlib import sha256


_COACH_V1 = '8fd00360bb7d774815523a313b5302db096e03dc64286c615c35eecc6532de2d'
_FACILITY_V3 = '24915aded66cc8bc1a4c513bb00fd333c1111358fc76f7572361ae141c45c5c4'
_BEFORE = {
    'jc_coach.py': 'f6ff0193de70e3912a4a5b2866cb5f217298d018286ef456f7cffe26182bc751',
    'facility_planner.py': '39c277d7164f6884e3dee921986cb6e6ce2b977c0368c7037f1718f3369405f9',
    'policy.py': '680581b9ca68e63b786e18ccc764b61ebdf817f1b49fbe1a8ee94e363ebb3144',
    'event_policy.py': '3cddf60d81898c638e21234a6564e1b60d8d1c00e19e2a328cf21dd0c9655fb6',
}
_AFTER = {
    'jc_coach.py': '4c0a540d2e4f137586c3c1cda7a26490b788da6127445b97d1eedaffba15448c',
    'facility_planner.py': 'fca41be69e3cb7457864c59528438f0933ab5a63cf9ab368eed7e9ea90721edb',
    'policy.py': '2fe8e2b695624c99d7b1e3e7e9169310436973396ab8e587c9a81d62b9ab4e6e',
    'event_policy.py': '85d8ae59bba475b303666a1d3719cbd5ed724950081e2d34ac2358f827ee9d43',
}


def matches_coach_contract(raw, saved, current):
    if saved == current:
        return True
    if sha256(raw).hexdigest() != _COACH_V1:
        return False
    sources = current['source_sha256']
    if any(sources.get(name) != digest for name, digest in _AFTER.items()):
        return False
    return saved == {**current, 'source_sha256': sources | _BEFORE}


def matches_facility_contract(raw, saved, current):
    if saved == current:
        return True
    return (sha256(raw).hexdigest() == _FACILITY_V3
            and current['planner_sha256'] == _AFTER['facility_planner.py']
            and saved == {**current, 'planner_sha256': _BEFORE['facility_planner.py']})
