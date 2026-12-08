"""Initialize only. Does not support --run or call the trainer."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import train_jc_room_auto as launcher

def main():
    baseline = json.loads((ROOT / 'production-baseline.json').read_text('utf-8'))
    st = baseline['state']
    cfg = st['config']
    prefs = Path(cfg['preferences_path'])
    args = ['--root', str(launcher.TRIAL_ROOT), '--init',
            '--checkpoint', str(launcher.INITIAL), '--checkpoint-sha256', launcher.INITIAL_SHA,
            '--release', st['release']['descriptor_path'], '--release-sha256', st['release']['descriptor_sha256'],
            '--runtime', cfg['runtime'], '--episodes-per-batch', '32', '--workers', '11',
            '--update-device', 'dml:0', '--gpu-option-batch', '128',
            '--train-seed', str(st['next_seed']),
            '--train-seed-count', str(cfg['train_seed_end'] - st['next_seed']),
            '--pool-preferences', str(prefs), '--skip-luna']
    for seed in cfg['holdout_seeds']:
        args += ['--holdout-seed', str(seed)]
    return launcher.main(args)

if __name__ == '__main__':
    raise SystemExit(main())
