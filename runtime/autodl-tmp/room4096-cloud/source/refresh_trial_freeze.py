"""Packaging repair ONLY for this never-started round-zero trial; no training."""
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import train_jc_room_auto as launch

def main():
    path = launch.TRIAL_ROOT / 'state.json'
    with launch.writer_lock():
        state = launch.read_json(path)
        assert (state['status'], state['rounds_completed'], state['pending'], state['report']) == ('ready',0,None,None)
        assert not any((launch.TRIAL_ROOT/'work').iterdir())
        assert launch.trial_initial_references(state)
        baseline = launch.read_json(ROOT/'production-baseline.json')
        production_state = Path('D:/Uma-Training-Ops/room-auto-20261128/training-ready-8/state.json')
        launch.pin(production_state, baseline['state_sha256'])
        for rel, record in baseline['files'].items():
            launch.pin(Path(baseline['source'])/rel, record['sha256'])
        for rel, record in launch.read_json(ROOT/'copied-dependencies.json').items():
            launch.pin(ROOT/rel, record['sha256'])
            launch.pin(record['source'], record['sha256'])
        before = launch.artifact(path)
        state['config']['sources'] = launch.source_freeze()
        launch.atomic_json(path, state)
        launch.verify_freeze(state['config'])
        record = dict(schema='jc-room256-packaging-freeze-refresh/v1', reason='isolated dependency closure',
                      prior_state=before, final_state=launch.artifact(path), rounds_completed=0,
                      pending=None, training_started=False,
                      source_sha256=launch.sha(path),
                      frozen_source_digest=__import__('hashlib').sha256(launch.json_bytes(state['config']['sources'])).hexdigest())
        (ROOT/'packaging-freeze-refresh.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(record))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
