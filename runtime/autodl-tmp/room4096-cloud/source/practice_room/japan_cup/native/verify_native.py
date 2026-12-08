"""Black-box, offline acceptance checks for the shipped Windows executable."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import os

ROOT = Path(__file__).resolve().parent
EXE = ROOT / 'japan_cup.exe'
GATE_HASH = 'c10cf5c04d45742ca71c44ad84d07b74d00ba150023e4d5a8377438a5305b081'
PRIORITY = (101331, 200262, 201562, 203122, 210361, 203652, 202532, 203362,
            203472, 203222, 202981, 202712)
REQUEST = dict(stats=[1540, 1080, 1200, 850, 1080], turf=7, middle=7, senko=7,
               rarity=5, skills=[dict(id=k, level=4 if k == 101331 else 1) for k in PRIORITY])


def execute(exe, request):
    return subprocess.check_output([exe], input=json.dumps(request).encode(), timeout=45)


def verify_quarters(exe, compare_exe):
    active = {}
    for skill in (203441, 203442, 113301211):
        request = {**REQUEST, 'skills':[dict(id=skill, level=1)]}
        raw = execute(exe, request)
        if compare_exe:
            assert execute(compare_exe, request) == raw
        triggered = outside_random = no_overtake = 0
        starts = set()
        for run in json.loads(raw)['runs']:
            window, = run['quarter_windows']
            assert window['id'] == skill
            lo, hi = window['random_start_m'], window['random_end_m']
            assert 1600 <= lo <= 1690 and 1610 <= hi <= 1700 and abs(hi - lo - 10) < .001
            starts.add(lo)
            events = [a for a in run['activations'] if a['id'] == skill]
            assert len(events) <= 1
            for a in events:
                assert (a['random_start_m'], a['random_end_m']) == (lo, hi)
                distance = a['distance_m']
                assert 1600 <= distance <= 1700
                inside = lo <= distance <= hi
                if skill == 113301211:
                    assert inside or a['is_overtake']
                else:
                    assert inside and 1 <= a['race_position'] <= 9
                triggered += 1
                outside_random += not inside
                no_overtake += not a['is_overtake']
                span, = [s for s in run['skill_spans'] if s['id'] == skill]
                assert span['start'] == a['raw_seconds'] and abs(span['end'] - span['start'] - 2.88) < .08
        assert len(starts) > 1 and 0 < triggered < 36
        if skill == 113301211:
            assert outside_random > 0 and no_overtake > 0
        active[skill] = dict(activations=triggered, outside_random=outside_random, without_overtake=no_overtake)
    return active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare-exe', type=Path)
    parser.add_argument('--exe', type=Path, default=EXE)
    args = parser.parse_args()
    exe = args.exe.resolve()
    raw = execute(exe, REQUEST)
    assert execute(exe, REQUEST) == raw, 'new-process nondeterminism'
    if args.compare_exe:
        assert execute(args.compare_exe.resolve(), REQUEST) == raw, 'clean build differs'
    catalog = json.loads(subprocess.check_output([exe, '--skill-catalog']))
    assert set(PRIORITY) <= set(catalog['supported_ids'])
    assert catalog['partial_ids'] == [101331] and 901331 in catalog['alpha_ids']
    assert {203441, 203442, 113301211} <= set(catalog['alpha_ids']) <= set(catalog['supported_ids'])
    patch_sha = json.loads((ROOT / 'data_manifest.json').read_bytes())['community_patch']['sha256']
    assert catalog['community_patch_sha256'] == patch_sha
    result = json.loads(raw)
    assert result['community_patch_sha256'] == patch_sha
    assert result['schema'] == 'japan-cup-native-v2'
    races = result['runs']
    gates = [r['gate_number'] for r in races]
    assert gates == result['gate_schedule']
    assert hashlib.sha256(json.dumps(gates, separators=(',', ':')).encode()).hexdigest() == GATE_HASH
    assert result['gate_schedule_sha256'] == GATE_HASH
    for block in (gates[:18], gates[18:]):
        assert sorted(block) == list(range(1, 19))
    assert [r['seed'] for r in races] == list(range(240001, 240037))
    assert len({o['reference_id'] for o in result['opponents']}) == 17
    outer = lucky = 0
    for r in races:
        gate = r['gate_number']
        frame = (1,1,2,2,3,3,4,4,5,5,6,6,7,7,7,8,8,8)[gate-1]
        assert r['frame_number'] == frame and r['horse_number'] == gate
        assert r['player_index'] == gate-1 and r['player_id'] == 'chrono-genesis'
        assert r['opponent_horse_numbers'] == [n for n in range(1, 19) if n != gate]
        assert r['winner_raw_seconds'] <= r['raw_seconds']
        assert (r['finish_order'] == 1) == (r['winner_number'] == gate)
        shift = r['winner_finish_seconds'] - result['finish_time_coef'] * r['winner_raw_seconds']
        assert abs(r['finish_seconds'] - (shift + result['finish_time_coef'] * r['raw_seconds'])) < 5e-5
        assert r['finish_seconds'] == r['finish_time_scaled']
        active = r['activation_ids']
        assert set(active) <= set(PRIORITY)
        assert (200262 in active) == (frame >= 6)
        assert 201562 not in active or frame == 7
        outer += 200262 in active
        lucky += 201562 in active
    assert outer == 16 and 0 < lucky < 6
    for k in PRIORITY:
        assert any(k in r['activation_ids'] for r in races), f'no activation observed for {k}'
    assert abs(result['score'] + sum(r['raw_seconds'] for r in races)/36) < 1e-9
    assert any(r['finish_order'] > 1 and r['raw_seconds'] > r['winner_raw_seconds'] for r in races)
    for change in ({'skills':[{'id':987654321,'level':1}]}, {'stats':[0]*5}):
        p = subprocess.run([exe], input=json.dumps({**REQUEST, **change}).encode(), capture_output=True)
        assert p.returncode and not p.stdout and p.stderr
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.run([exe], input=json.dumps(REQUEST).encode(), capture_output=True,
                           env={**os.environ, 'LOCALAPPDATA':empty})
        assert p.returncode and not p.stdout and b'install_data.py' in p.stderr
    quarters = verify_quarters(exe, args.compare_exe)
    print(json.dumps(dict(races=len(races), gates_sha256=GATE_HASH, outer=outer, lucky=lucky, quarters=quarters,
                          mean_raw=result['mean_raw_seconds'], mean_scaled=result['mean_scaled_seconds'],
                          paired_clean_build=args.compare_exe is not None)))


if __name__ == '__main__':
    main()
