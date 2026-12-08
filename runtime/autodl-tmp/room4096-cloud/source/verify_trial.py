"""Read-only preflight or tiny synthetic checks. No trainer, rollout, race or DML allocation."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import uuid

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import train_jc_room_auto as launch
import finetune_jc_ppo256 as fine
from practice_room.advisor import jc_ppo_deep as deep, jc_ppo256 as core
from practice_room.advisor import jc_room_policy, jc_ppo_torch, jc_auto_training_report as report

def preflight():
    assert ROOT == Path('E:/Uma-Training-Ops/room256-trial-source')
    state = launch.read_json(launch.TRIAL_ROOT / 'state.json')
    cfg = state['config']
    assert cfg['trial_root'] == str(launch.TRIAL_ROOT)
    assert (cfg['episodes_per_batch'], cfg['workers'], cfg['update_device'],
            cfg['gpu_option_batch'], cfg['update_blas_threads']) == (32, 11, 'dml:0', 128, 4)
    assert cfg['race_objective'] == launch.BEST_OF_THREE_OBJECTIVE
    assert cfg['optimizer_overrides'] == dict(learning_rate=2e-5, epochs=2, batch_size=64)
    assert cfg['skip_luna'] is True and not cfg.get('owned_archive_owner') and not cfg.get('storage_registry')
    launch.verify_freeze(cfg)
    launch.release_assets(state['release'])  # Hash/descriptor verification only; never execute the EXE.
    launch.pin(launch.TRIAL_PROVENANCE, launch.TRIAL_PROVENANCE_SHA)
    launch.verify_artifact(state['current'])
    model = fine.load_checkpoint(state['current']['path'], launch.ARCH)
    assert (model.hidden_size, model.depth, model.token_dim) == (256, 5, 512)
    assert sum(v.size for v in model.params.values()) == 2004353
    assert model.params['ctx_down'].shape == (2, 256, 256)
    assert model.params['ctx_up'].shape == (2, 256, 256)
    assert model.params['obs_query'].shape == (256, 64)
    assert jc_room_policy.checkpoint_shapes() == deep._shapes(launch.ARCH)
    assert fine.decision_context_contract(launch.ARCH)['adapter_parameter_count'] == sum(
        v.size for k, v in model.params.items() if k.startswith('ctx_'))
    launch.best_of_three_references(state, report)
    runtime_assets = ROOT / 'runtime-assets.json'
    if runtime_assets.exists():
        for rel, expected in json.loads(runtime_assets.read_text('utf-8')).items():
            launch.pin(ROOT / rel, expected)
    command = launch.trainer_command(cfg, dict(parent=state['current'], seed_start=state['next_seed']),
                                    launch.TRIAL_ROOT / 'work' / 'NOT_STARTED')
    for flag, expected in (('--architecture', launch.ARCH), ('--episodes-per-batch', '32'), ('--workers', '11'),
                           ('--gpu-option-batch', '128'), ('--update-blas-threads', '4'),
                           ('--race-objective', launch.BEST_OF_THREE_OBJECTIVE), ('--update-device', 'dml:0')):
        assert command[command.index(flag)+1] == expected
    for cli in (['--run','--continuous'], ['--resume','--run','--continuous'], ['--pause'], ['--status']):
        parsed = launch.arguments(['--root', str(launch.TRIAL_ROOT), *cli])
        assert parsed.rounds is None
    return state, model, command

def forward_checks(model):
    import torch
    torch.set_num_threads(1)
    tensor = lambda x: torch.as_tensor(np.array(x, copy=True), dtype=torch.float64)
    weights = {name:tensor(value) for name,value in model.params.items()}
    errors = {}
    for kind in core.KINDS:
        options = []
        for index in range(2):
            feat = [0.0] * deep.v3.FEATURE_DIM
            feat[0] = 0.1 * (index+1)
            option = dict(id=str(index), features=feat, cards=[], decision_features=[0.1]*32)
            if index == 0 and kind != 'deck':
                option['visible_state'] = {'global':[0.1]*94, 'items':[[0.2]*24]}
            options.append(option)
        phase = deep.v3._phase(kind)
        pack = model.pack_options(options, kind)
        expected, cache = model.forward(model.params, phase, pack)
        hidden = jc_ppo_torch._forward(torch, weights, model.depth, tuple(tensor(x) for x in pack[:5]))
        if kind != 'deck':
            hidden = jc_ppo_torch._visible_hidden(torch, weights, hidden,
                                                [SimpleNamespace(pack=pack)], 2, tensor)
        if phase in deep._CONTEXT_BRANCH:
            hidden = jc_ppo_torch._context_hidden(torch, weights, hidden, tensor(pack[5]),
                                                deep._CONTEXT_BRANCH[phase], 1, 2)
        actual = (hidden @ weights['heads'][phase]).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(hidden.numpy(), cache[-1], rtol=1e-10, atol=1e-10)
        assert np.isfinite(expected).all()
        errors[kind] = float(np.max(np.abs(actual-expected)))
    return errors

def cache_checks(initial, work):
    """Execute actual evaluation coordination with synthetic rows and a fake evaluator."""
    deck = [['synthetic-card', 50]]
    panel = dict(schema='jc-auto-evaluation-panel/v1', jobs=[], race_seeds=list(launch.RACE_SEEDS),
                 gates_sha256=launch.GATE_SHA, policy_mode='synthetic-test-only', action_selection='sample',
                 release={}, freeze_sha256='synthetic-freeze')
    for seed in initial['config']['holdout_seeds']:
        for group in ('FIXED','OPEN'):
            job = dict(seed=seed, group=group, policy_seed=seed*1009+256001)
            if group == 'FIXED': job['deck'] = deck
            panel['jobs'].append(job)
    calls = []
    def fake_evaluate(checkpoint, current_panel, frozen, output, **kwargs):
        # Simulated failures, no career/race/EXE or optimizer invocation.
        checksum = kwargs['expected_sha256']
        calls.append(checksum)
        rows = [dict(job=deepcopy(job), checkpoint_sha256=checksum, seed=job['seed'],
                     policy_seed=job['policy_seed'], opening=dict(seed=job['seed'], deck=deck),
                     deck=deck, deck_mode=job['group'].lower(), action_selection='sample',
                     policy_mode=panel['policy_mode'], terminal=dict(status='eliminated', turn=1,
                     mean_raw_seconds=None, samples=[], reason='synthetic-test-only')) for job in panel['jobs']]
        manifest = dict(head_to_head=True, checkpoint_sha256=checksum,
                        episodes=[{'job':deepcopy(job)} for job in panel['jobs']])
        return report.evaluation_from_rows(current_panel, rows, checkpoint_sha256=checksum,
                                           manifest=manifest, head_to_head=True)
    def new_attempt(root, label):
        directory = work / (label+'-'+uuid.uuid4().hex)
        directory.mkdir()
        return directory
    state = deepcopy(initial)
    assert launch.best_of_three_references(state, report) == {}
    wrong = deepcopy(state)
    wrong['baseline']['sha256'] = '0'*64
    try:
        launch.best_of_three_references(wrong, report)
        raise AssertionError('Unauthenticated fresh seed was accepted')
    except RuntimeError:
        pass
    # All-failure first and second rounds ensure best=None is a supported cache path.
    with patch.object(report,'build_panel', return_value=panel), \
         patch.object(report,'evaluate_checkpoint', side_effect=fake_evaluate), \
         patch.object(launch,'new_attempt', side_effect=new_attempt), \
         patch.object(launch,'emit_coordinator_log'), patch.object(launch,'emit_coordinator_timing'):
        for round_number in (1, 2):
            candidate = work / f'candidate-{round_number}.synthetic'
            candidate.write_text(f'NOT A CHECKPOINT: synthetic cache test {round_number}', encoding='utf-8')
            trained = dict(checkpoint=launch.artifact(candidate), timing=dict(wall_seconds=0.0))
            state['pending'] = dict(round=round_number, release=state['release'], parent=state['current'],
                                    seed_start=state['next_seed'])
            _, result, models, saved_panel = launch.evaluate_phase(launch.TRIAL_ROOT, state, trained,
                                                                  {'batches':[]}, {}, [])
            assert result['best'] is None and models['best'] is None
            assert all('best_of_three' in row['summary'] for row in
                       (result['baseline'], result['previous'], result['current']))
            state = dict(state, **models, panel=saved_panel, pending=None, report={'test_only':True},
                         rounds_completed=round_number, next_seed=state['next_seed']+32)
            refs = launch.best_of_three_references(state, report)
            assert set(refs) == {'baseline','previous'}
            assert all(row['summary']['best_of_three']['eligible'] is False for row in refs.values())
    assert calls == [initial['baseline']['sha256'],
                     launch.sha(work/'candidate-1.synthetic'), launch.sha(work/'candidate-2.synthetic')]
    # Corrupt and missing incumbent caches are rejected, not silently replayed.
    wrong = deepcopy(state)
    wrong['baseline']['evaluation'] = None
    try:
        launch.best_of_three_references(wrong, report)
        raise AssertionError('Missing old baseline cache was accepted')
    except RuntimeError:
        pass
    return dict(synthetic_rounds=2, evaluator_calls=len(calls), baseline_evaluated_once=True,
                second_round_only_candidate=True, all_ineligible_best_none=True,
                unauthenticated_seed_rejected=True, missing_old_cache_rejected=True,
                synthetic_only=True)

def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--preflight', action='store_true')
    options = args.parse_args()
    state, model, command = preflight()
    if options.preflight:
        print('256 trial read-only preflight OK; no training started.')
        return 0
    work = ROOT / 'verification' / uuid.uuid4().hex
    work.mkdir(parents=True)
    errors = forward_checks(model)
    parent = json.loads(launch.TRIAL_PROVENANCE.read_text('utf-8'))['parent']['path']
    for loader in (lambda: fine.load_checkpoint(parent, launch.ARCH), lambda: launch.room_npz(Path(parent))):
        try:
            loader()
            raise AssertionError('4096 production checkpoint was accepted as 256')
        except (RuntimeError, ValueError):
            pass
    checks = cache_checks(state, work)
    output = dict(status='passed_scoped_offline_checks', architecture=launch.ARCH,
                  parameter_count=sum(w.size for w in model.params.values()),
                  cpu_torch_numpy_forward_max_errors=errors, cache_checks=checks,
                  production_4096_rejected=True, trainer_command_constructed_only=command,
                  training_executed=False, rollouts_executed=False, native_races_executed=False,
                  gpu_test_executed=False, data_state_untouched_by_tests=True)
    path = ROOT / 'verification-results.json'
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(output, ensure_ascii=False))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
