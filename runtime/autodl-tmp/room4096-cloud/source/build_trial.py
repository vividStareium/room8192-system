"""One-time packaging utility. Never invokes training or a native race."""
from pathlib import Path
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
ARCH = 'deep256_room256_trial'
DATA = Path('D:/Uma-Training-Ops/room-auto-20261128/training-room256-trial')

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def patch(rel, before, after):
    path = ROOT / rel
    text = path.read_text('utf-8')
    assert text.count(before) == 1, (rel, before[:100], text.count(before))
    path.write_text(text.replace(before, after), encoding='utf-8', newline='\n')

def main():
    # Every exact-string room architecture gate in the snapshot uses the new name.
    for path in ROOT.rglob('*.py'):
        if path.name == 'build_trial.py':
            continue
        raw = path.read_text('utf-8')
        if 'deep4096_room256' in raw:
            path.write_text(raw.replace('deep4096_room256', ARCH), encoding='utf-8', newline='\n')
    deep = 'practice_room/advisor/jc_ppo_deep.py'
    patch(deep, 'for arch in CONTEXT_ARCHITECTURES}})',
          'for arch in CONTEXT_ARCHITECTURES},\n'
          '                            ROOM_ARCHITECTURE: (256, 5, 512, 32 * 1024 * 1024)})')
    patch(deep, '    if architecture in VISIBLE_ARCHITECTURES:\n        return _SHAPES_VISIBLE',
          '    if architecture == ROOM_ARCHITECTURE:\n'
          '        return {name: tuple(256 if axis == 4096 else axis for axis in shape)\n'
          '                for name, shape in _SHAPES_VISIBLE.items()}\n'
          '    if architecture in VISIBLE_ARCHITECTURES:\n        return _SHAPES_VISIBLE')
    patch(deep, '    if architecture == ROOM_ARCHITECTURE:\n        if not isinstance(old_model, DeepModel)',
          '    if architecture == ROOM_ARCHITECTURE:\n'
          '        raise ValueError("Trial seed must be explicitly sliced; implicit migration is disabled")\n'
          '    if architecture == "__unused_legacy_room_migration__":\n        if not isinstance(old_model, DeepModel)')
    patch(deep, '        shapes = _shapes(candidates[0])\n        limit = _config(candidates[0])[3]',
          '        # Metadata chooses between equal member sets with different widths.\n'
          '        shapes = {name: max((_shapes(arch)[name] for arch in candidates), key=math.prod)\n'
          '                  for name in _shapes(candidates[0])}\n'
          '        limit = max(_config(arch)[3] for arch in candidates)')
    patch(deep, '        # Validate every parameter header before allocating even the first weight.',
          '        shapes = _shapes(architecture)\n'
          '        limit = _config(architecture)[3]\n'
          '        if length > limit or total > limit:\n'
          '            raise ValueError("checkpoint exceeds metadata-selected architecture limit")\n'
          '        # Validate every parameter header before allocating even the first weight.')
    fine = 'finetune_jc_ppo256.py'
    patch(fine, "        dimensions = (1536, 4, 128) if architecture == 'deep1536' else (4096, 5, 512)",
          "        dimensions = deep_api()._config(architecture)[:3]")
    patch(fine, "        expected = {**CONTEXT256_SHAPES, **(VISIBLE256_SHAPES if visible else {})}",
          "        expected = {k: shape for k, shape in deep_api()._shapes(architecture).items()\n"
          "                    if k.startswith(('ctx_', 'obs_'))}")
    patch(fine, '        total = 82183553 if visible else 81651713',
          '        total = sum(math.prod(shape) for shape in deep_api()._shapes(architecture).values())')
    patch(fine, 'adapter_parameter_count=4473856,',
          "adapter_parameter_count=sum(math.prod(shape) for name, shape in\n"
          "                                    deep_api()._shapes(architecture).items() if name.startswith('ctx_')),")

    import numpy as np
    from practice_room.advisor import jc_ppo_deep as codec
    parent = Path('D:/Uma-Training-Ops/room-auto-20261128/training-ready-8/work/round-000007-train-q7puqw6x/train/checkpoint.npz')
    parent_sha = '4ac967487fcb76bac11d12afc54e93614941a91e54002a06bc9258223480dddf'
    assert digest(parent) == parent_sha
    shapes = codec._shapes(ARCH)
    assert sum(math.prod(s) for s in shapes.values()) == 2004353
    params = {}
    slicing = {}
    with np.load(parent, allow_pickle=False) as archive:
        meta = json.loads(archive['metadata'].tobytes())
        assert meta['architecture'] == 'deep4096_room256' and meta['hidden_size'] == 4096
        assert set(archive.files) == {'metadata', *shapes}
        for name, shape in shapes.items():
            weight = archive[name]
            assert weight.dtype == np.float64
            assert weight.ndim == len(shape)
            assert all(before == after or (before, after) == (4096, 256)
                       for before, after in zip(weight.shape, shape))
            params[name] = weight[tuple(slice(0, n) for n in shape)].copy()
            slicing[name] = {'parent_shape': list(weight.shape), 'trial_shape': list(shape)}
    model = codec._model(params, architecture=ARCH)
    seed = ROOT / 'seed' / 'room256-seed.npz'
    seed.parent.mkdir()
    codec.save_model(model, seed)
    assert seed.stat().st_size < 20 * 1024**2
    baseline = json.loads((ROOT / 'production-baseline.json').read_text('utf-8'))
    st = baseline['state']
    provenance = dict(schema='jc-room256-trial-seed/v1', architecture=ARCH, trial_root=str(DATA),
                      production_state_sha256=baseline['state_sha256'],
                      parent=dict(path=str(parent), sha256=parent_sha),
                      seed=dict(path=str(seed), sha256=digest(seed)),
                      seed_method='First 256 ancestral trunk channels, both axes of residual matrices, '
                                  'and trunk axes of heads/value/ctx_down/ctx_up/obs_query/obs_up; '
                                  'all token512, context256 and observation dimensions unchanged. '
                                  'Deterministic weights-only selection; not behavior preserving; no optimizer state.',
                      slicing=slicing, parameter_count=2004353, next_seed=st['next_seed'],
                      release=st['release'], reference_profile=st['config']['reference_profile'],
                      preferences_sha256=st['config']['preferences_sha256'])
    prov = ROOT / 'seed-provenance.json'
    prov.write_text(json.dumps(provenance, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

    launcher = 'train_jc_room_auto.py'
    patch(launcher, "INITIAL = Path('D:/Uma-Training-Ops/room-parity-20261128/deep256_room256_trial.npz')",
          "INITIAL = REPO / 'seed/room256-seed.npz'")
    patch(launcher, "INITIAL_SHA = '44ff1c859e13fa6471c29618eb7aa9ed206a3c4fe5456f32d52d759bef470fe1'",
          f"INITIAL_SHA = '{digest(seed)}'")
    patch(launcher, "ARCHIVE_ROOT = Path('F:/Uma-Training-Ops/room-auto-archives-v1')",
          'ARCHIVE_ROOT = REPO / "archive-unused"')
    patch(launcher, "ARCH = 'deep256_room256_trial'",
          "ARCH = 'deep256_room256_trial'\n"
          f"TRIAL_ROOT = Path({str(DATA)!r})\n"
          "TRIAL_PROVENANCE = REPO / 'seed-provenance.json'\n"
          f"TRIAL_PROVENANCE_SHA = '{digest(prov)}'")
    patch(launcher, "                  archive_root=str(local_path(args.archive_root)), reference_profile=profile)",
          "                  archive_root=str(local_path(args.archive_root)), reference_profile=profile,\n"
          "                  update_blas_threads=4, race_objective=BEST_OF_THREE_OBJECTIVE,\n"
          "                  trial_root=str(TRIAL_ROOT),\n"
          "                  trial_seed_identity=dict(path=str(TRIAL_PROVENANCE), sha256=TRIAL_PROVENANCE_SHA))")
    helper = '''def trial_initial_references(state):
    """Only the authenticated round-zero 256 seed may lack review caches."""
    if state['rounds_completed'] != 0:
        return False
    config = state['config']
    pin(TRIAL_PROVENANCE, TRIAL_PROVENANCE_SHA)
    proof = read_json(TRIAL_PROVENANCE)
    require(config.get('trial_root') == str(TRIAL_ROOT) == proof['trial_root'] and
            config.get('trial_seed_identity') == dict(path=str(TRIAL_PROVENANCE), sha256=TRIAL_PROVENANCE_SHA) and
            proof['architecture'] == ARCH and state.get('panel') is None and state['report'] is None and
            state['previous'] is None and state['best'] is None and
            state['baseline'] == state['current'] == dict(proof['seed'], evaluation=None) and
            state['next_seed'] == proof['next_seed'] and state['release'] == proof['release'] and
            config['race_objective'] == BEST_OF_THREE_OBJECTIVE and
            config['reference_profile'] == proof['reference_profile'],
            'Fresh trial baseline exception requires the authenticated round-zero seed and root')
    verify_artifact(proof['seed'])
    room_npz(Path(proof['seed']['path']))
    pending = state.get('pending')
    require(pending is None or (pending['round'] == 1 and pending['parent'] == state['current'] and
                               pending['release'] == state['release'] and pending['seed_start'] == proof['next_seed']),
            'Fresh trial pending parent differs')
    return True


'''
    patch(launcher, 'def best_of_three_references(state, report_api):\n',
          helper + 'def best_of_three_references(state, report_api):\n'
          '    if trial_initial_references(state):\n        return {}\n')
    patch(launcher, "        record = state[role]\n        row = read_best_of_three_cache",
          "        record = state[role]\n"
          "        if role == 'best' and record is None and config.get('trial_root') == str(TRIAL_ROOT):\n"
          "            continue  # Ineligible early rounds may legitimately have no best.\n"
          "        row = read_best_of_three_cache")
    patch(launcher, "    best_transition = config.get(BEST_OF_THREE_TRANSITION)\n    if objective == BEST_OF_THREE_OBJECTIVE:",
          "    best_transition = config.get(BEST_OF_THREE_TRANSITION)\n"
          "    initial_trial = objective == BEST_OF_THREE_OBJECTIVE and trial_initial_references(state)\n"
          "    if objective == BEST_OF_THREE_OBJECTIVE:")
    patch(launcher, "        require(panel == expected_panel, 'Best-of-three evaluation panel changed outside the pinned source transition')",
          "        require(initial_trial or panel == expected_panel,\n"
          "                'Best-of-three evaluation panel changed outside the pinned source transition')")
    patch(launcher, "                    require(objective is None or name == 'current', 'Best-of-three historical reference replay is disabled')",
          "                    require(objective is None or name == 'current' or (initial_trial and name == 'baseline'),\n"
          "                            'Best-of-three historical reference replay is disabled')")
    patch(launcher, "            points[name] = result\n    # An old best",
          "            if objective == BEST_OF_THREE_OBJECTIVE:\n"
          "                result = report_api.with_best_of_three_metrics(result)\n"
          "                cache[checksum] = result\n"
          "            points[name] = result\n    # An old best")
    patch(launcher, "    root, base = local_path(args.root), local_path(WORK_BASE)",
          "    root, base = local_path(args.root), local_path(WORK_BASE)\n"
          "    require(REPO == local_path('E:/Uma-Training-Ops/room256-trial-source') and root == local_path(TRIAL_ROOT),\n"
          "            'This snapshot operates only on its dedicated 256 trial root')\n"
          "    require(not (args.enable_owned_archive or args.adopt_performance_profile or args.adopt_best_of_three_profile\n"
          "                 or args.release_admission or args.storage_manifest), 'Production transitions are disabled in this trial')")
    print(json.dumps({'architecture': ARCH, 'parameters':2004353, 'seed_bytes':seed.stat().st_size,
                      'seed_sha256':digest(seed), 'provenance_sha256':digest(prov)}))

if __name__ == '__main__':
    main()
