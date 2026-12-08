"""Offline preferred-score regression; set UMA_LEASE256A_TEST_ROOT to a private directory.

Run with python -B -m unittest -v test_jc_room_auto. All fixtures are synthetic;
these tests never run a trainer or open a production work root.
"""
import copy
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import gzip
import hashlib
import json
import os
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

sys.dont_write_bytecode = True
import train_jc_room_auto as room


class ResumeUpdateSettingsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='room256-resume-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.live_sources = {room.LAUNCHER_SOURCE: room.LAUNCHER_LOAD_SHA, room.FINETUNE_SOURCE: 'a' * 64}
        old_sources = dict(self.live_sources, **{room.LAUNCHER_SOURCE: '1' * 64})
        self.state = dict(status='paused', pending=None, config=dict(
            workers=11, episodes_per_batch=32, update_device='dml:0', gpu_option_batch=128, update_blas_threads=4,
            optimizer_overrides=room.OPTIMIZER_OVERRIDES.copy(),
            race_objective=room.BEST_OF_THREE_OBJECTIVE, train_seed_start=100, train_seed_end=200,
            holdout_seeds=[1, 2], min_free_bytes=2 * room.GIB, min_c_free_bytes=0, min_e_free_bytes=0,
            sources=old_sources, runtime='fixture-python', runtime_sha256='b' * 64,
            preferences_path=str(self.root / 'absent.json'), preferences_sha256=None))
        mocks = self.enterContext(ExitStack())
        mocks.enter_context(patch.object(room, 'TRIAL_ROOT', self.root))
        mocks.enter_context(patch.object(room, 'source_freeze', return_value=self.live_sources))
        mocks.enter_context(patch.object(room, 'runtime_binary', return_value=Path(sys.executable)))
        mocks.enter_context(patch.object(room, 'pin'))
        self.save = mocks.enter_context(patch.object(room, 'save_state'))

    def test_resume_flags_update_the_plan_and_trainer_command(self):
        args = room.arguments(['--root', str(self.root), '--resume', '--gpu-option-batch', '256',
                               '--update-blas-threads', '8', '--ppo-batch-size', '512', '--ppo-epochs', '16'])
        resumed = room.resume_training(self.root, self.state, gpu_option_batch=args.gpu_option_batch,
                                       update_blas_threads=args.update_blas_threads, ppo_batch_size=args.ppo_batch_size,
                                       ppo_epochs=args.ppo_epochs)
        config = resumed['config']
        self.assertEqual((8, 256), (config['update_blas_threads'], config['gpu_option_batch']))
        self.assertEqual(self.live_sources, config['sources'])
        self.assertEqual('1' * 64, self.state['config']['sources'][room.LAUNCHER_SOURCE])
        self.assertEqual(4, self.state['config']['update_blas_threads'])
        expected_optimizer = dict(learning_rate=2e-5, batch_size=512, epochs=16)
        self.assertEqual(expected_optimizer, config['optimizer_overrides'])
        self.assertEqual(room.OPTIMIZER_OVERRIDES, self.state['config']['optimizer_overrides'])
        checkpoint = self.root / 'fixture.npz'
        metadata = json.dumps(dict(architecture=room.ARCH, room_action_schema='jc-room-action/v1')).encode('utf-8')
        header = ("{'descr': '|u1', 'fortran_order': False, 'shape': (%d,)}" % len(metadata)).encode('latin-1')
        header += b' ' * ((-(10 + len(header) + 1)) % 16) + b'\n'
        raw = b'\x93NUMPY\x01\x00' + len(header).to_bytes(2, 'little') + header + metadata
        with zipfile.ZipFile(checkpoint, 'w') as archive:
            archive.writestr('metadata.npy', raw)
        command = room.trainer_command(config, dict(parent={'path': str(checkpoint)}, seed_start=100), self.root)
        for flag, value in [('--update-blas-threads', '8'), ('--gpu-option-batch', '256'),
                            ('--ppo-batch-size', '512'), ('--ppo-epochs', '16')]:
            self.assertEqual(value, command[command.index(flag) + 1])
        child_args = command[command.index('--_trainer-child') + 1:]
        fine = Mock(OPTIMIZER={'learning_rate': 5e-5, 'other_option': 1})
        with patch.dict(sys.modules, {'finetune_jc_ppo256': fine}), patch.object(room, '_enable_linux_pdeathsig') as guard:
            self.assertEqual(0, room.main(['--_trainer-child', *child_args]))
        if room.IS_LINUX:
            guard.assert_called_once_with(os.getpid())
        self.assertEqual(dict(expected_optimizer, other_option=1), fine.OPTIMIZER)
        expected_trainer_args = child_args.copy()
        if room.IS_LINUX:
            start = expected_trainer_args.index('--_parent-pid')
            del expected_trainer_args[start:start + 2]
        for flag in ('--ppo-learning-rate', '--ppo-batch-size', '--ppo-epochs'):
            option_start = expected_trainer_args.index(flag)
            del expected_trainer_args[option_start:option_start + 2]
        self.assertEqual(expected_trainer_args, fine.arguments.call_args.args[0])
        fine.run.assert_called_once_with(fine.arguments.return_value)
        self.save.assert_called_once_with(self.root, resumed)

    def test_ppo_settings_accept_arbitrary_launcher_digests_and_preserve_other_settings(self):
        for pinned in ('1' * 64, '2' * 64, room.LAUNCHER_LOAD_SHA):
            self.state['config']['sources'][room.LAUNCHER_SOURCE] = pinned
            self.state['config']['optimizer_overrides'] = dict(learning_rate=2e-5, batch_size=100, epochs=5)
            with self.subTest(pinned=pinned):
                resumed = room.resume_training(self.root, self.state, ppo_batch_size=1)
                self.assertEqual(dict(learning_rate=2e-5, batch_size=1, epochs=5),
                                 resumed['config']['optimizer_overrides'])
                resumed = room.resume_training(self.root, resumed, ppo_epochs=1)
                self.assertEqual(dict(learning_rate=2e-5, batch_size=1, epochs=1),
                                 resumed['config']['optimizer_overrides'])
                self.assertEqual(self.live_sources, resumed['config']['sources'])

    def test_ppo_flags_reject_invalid_values_and_other_modes(self):
        root_args = ['--root', str(self.root)]
        for flag, maximum in [('--ppo-batch-size', room.PPO_LIMITS['batch_size']),
                              ('--ppo-epochs', room.PPO_LIMITS['epochs'])]:
            invalid = [('--resume', flag, value) for value in ('0', str(maximum + 1), '1.5')]
            invalid += [('--pause', flag, '1'), ('--init', flag, '1')]
            invalid += [('--resume', flag, '1', profile, 'a' * 64, 'b' * 64)
                        for profile in ('--adopt-performance-profile', '--adopt-best-of-three-profile')]
            for flags in invalid:
                with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as raised:
                    room.arguments([*root_args, *flags])
                self.assertEqual(2, raised.exception.code)

    def test_pending_round_rejects_all_overrides(self):
        self.state['pending'] = {'phase': 'trained'}
        for settings in (dict(update_blas_threads=8), dict(gpu_option_batch=256),
                         dict(ppo_batch_size=128), dict(ppo_epochs=4)):
            with self.subTest(settings=settings), self.assertRaisesRegex(RuntimeError, 'committed round boundary'):
                room.resume_training(self.root, self.state, **settings)
        self.save.assert_not_called()

    def test_invalid_plan_rejected_and_changed_source_allowed(self):
        invalid = [dict(update_blas_threads=0), dict(update_blas_threads=33),
                   dict(gpu_option_batch=31), dict(gpu_option_batch=8193)]
        invalid += [dict(ppo_batch_size=value) for value in (0, 8193, True, 1.5, '128')]
        invalid += [dict(ppo_epochs=value) for value in (0, 65, False, 1.5, '4')]
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises(RuntimeError):
                room.resume_training(self.root, self.state, **settings)
        self.state['config']['update_device'] = 'torch-cpu'
        with self.assertRaisesRegex(RuntimeError, 'requires CUDA or DML'):
            room.resume_training(self.root, self.state, gpu_option_batch=256)
        self.state['config']['update_device'] = 'dml:0'
        state = copy.deepcopy(self.state)
        state['config']['sources'][room.FINETUNE_SOURCE] = '0' * 64
        resumed = room.resume_training(self.root, state, update_blas_threads=8)
        self.assertEqual(self.live_sources, resumed['config']['sources'])
        self.save.assert_called_once()


class FrozenSourceVerificationTests(unittest.TestCase):
    def test_source_and_preferences_digest_drift_remain_provenance_only(self):
        config = dict(sources={'train_jc_room_auto.py': 'b' * 64}, preferences_sha256='d' * 64,
                      runtime='fixture-python', runtime_sha256='c' * 64)
        with patch.object(room, 'runtime_binary', return_value=Path('fixture-python')) as binary, \
             patch.object(room, 'pin') as pin:
            room.verify_freeze(config)
        binary.assert_called_once_with('fixture-python')
        pin.assert_called_once_with(Path('fixture-python'), 'c' * 64)

    def test_runtime_binary_pin_remains_enforced(self):
        config = dict(sources={'train_jc_room_auto.py': 'b' * 64},
                      runtime='fixture-python', runtime_sha256='c' * 64)
        with patch.object(room, 'runtime_binary', return_value=Path('fixture-python')) as binary, \
             patch.object(room, 'pin', side_effect=RuntimeError('runtime pin mismatch')) as pin:
            with self.assertRaisesRegex(RuntimeError, 'runtime pin mismatch'):
                room.verify_freeze(config)
        binary.assert_called_once_with('fixture-python')
        pin.assert_called_once_with(Path('fixture-python'), 'c' * 64)


class PreferredTrainingScoreTests(unittest.TestCase):
    def setUp(self):
        private_root = os.environ.get('UMA_LEASE256A_TEST_ROOT')
        if not private_root:
            self.skipTest('Set UMA_LEASE256A_TEST_ROOT to an exclusive external temporary directory')
        self.temp = tempfile.TemporaryDirectory(prefix='preferred-', dir=private_root)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / 'batch-0001'
        self.folder.mkdir()
        self.trained = {'report': {'path': str(Path(self.temp.name) / 'report.json')}}
        self.rollout = {'directory': 'batch-0001', 'head_to_head': True, 'episodes': []}
        self.report = {'batches': [{'rollout': self.rollout}]}

    def episode(self, player=117.2, rival=114.6, *, terminal=None):
        if terminal is None:
            terminal = {'status': 'ok', 'mean_raw_seconds': 117.3,
                        'samples': [{'raw_seconds': 117.3} for _ in range(36)]}
        name = f'episode-{len(self.rollout["episodes"]):04d}.json.gz'
        raw = gzip.compress(json.dumps({'terminal': terminal}).encode('utf-8'), mtime=0)
        (self.folder / name).write_bytes(raw)
        entry = {'path': name, 'sha256': hashlib.sha256(raw).hexdigest(),
                 'player_mean_raw_seconds': player, 'rival_mean_raw_seconds': rival}
        self.rollout['episodes'].append(entry)
        return entry

    def score(self):
        return room.preferred_training_score(self.trained, self.report)

    def test_distinct_no_rival_and_same_race_clocks_are_valid(self):
        self.episode()
        score = self.score()
        self.assertEqual(score['mean_raw_seconds'], 117.2)
        self.assertEqual(score['reference_mean_raw_seconds'], 114.6)
        self.assertTrue(score['same_race'])

    def test_round_21_distinct_clock_means_still_require_consistent_terminal_samples(self):
        player, rival = 117.207327312893341, 114.664445665147568
        no_rival_mean = 117.319861094156906
        terminal = {'status': 'ok', 'mean_raw_seconds': no_rival_mean,
                    'samples': [{'raw_seconds': no_rival_mean} for _ in range(36)]}

        self.episode(player, rival, terminal=terminal)
        score = self.score()
        self.assertEqual(score['mean_raw_seconds'], player)
        self.assertEqual(score['reference_mean_raw_seconds'], rival)

        # The no-rival field now matches the same-race player but disagrees with its own samples.
        self.rollout['episodes'].clear()
        terminal['mean_raw_seconds'] = player
        self.episode(player, rival, terminal=terminal)
        with self.assertRaisesRegex(RuntimeError, 'lacks a verified no-rival terminal mean'):
            self.score()

    def test_fastest_third_keeps_each_selected_rival_paired(self):
        for player, rival in ((120, 111), (116, 114), (119, 110), (117, 115)):
            self.episode(player, rival)
        score = self.score()
        self.assertEqual((score['selected_count'], score['eligible_count']), (2, 4))
        self.assertEqual(score['mean_raw_seconds'], 116.5)
        self.assertEqual(score['reference_mean_raw_seconds'], 114.5)

    def test_finished_career_requires_both_finite_positive_clocks(self):
        for key in ('player_mean_raw_seconds', 'rival_mean_raw_seconds'):
            for bad in (None, True, 0, -1, float('nan'), float('inf')):
                with self.subTest(key=key, value=bad):
                    self.rollout['episodes'] = []
                    self.episode()[key] = bad
                    with self.assertRaisesRegex(RuntimeError, 'lacks same-race reference times'):
                        self.score()

    def test_same_race_pair_requires_verified_terminal(self):
        for terminal in ({'status': 'failed'}, {'status': 'ok'},
                         {'status': 'ok', 'cached': True, 'mean_raw_seconds': 117.3,
                          'samples': [{'raw_seconds': 117.3} for _ in range(36)]}):
            with self.subTest(terminal=terminal):
                self.rollout['episodes'] = []
                self.episode(terminal=terminal)
                with self.assertRaisesRegex(RuntimeError, 'lacks a verified no-rival terminal mean'):
                    self.score()

    def test_terminal_sample_count_values_and_mean_remain_strict(self):
        valid = {'status': 'ok', 'mean_raw_seconds': 117.3,
                 'samples': [{'raw_seconds': 117.3} for _ in range(36)]}
        for mutation in ('count', 'mean', 'nan', 'bool', 'zero'):
            with self.subTest(mutation=mutation):
                terminal = copy.deepcopy(valid)
                if mutation == 'count':
                    terminal['samples'].pop()
                elif mutation == 'mean':
                    terminal['mean_raw_seconds'] += 0.01
                else:
                    terminal['samples'][0]['raw_seconds'] = {'nan': float('nan'), 'bool': True, 'zero': 0}[mutation]
                self.rollout['episodes'] = []
                self.episode(terminal=terminal)
                with self.assertRaisesRegex(RuntimeError, 'lacks a verified no-rival terminal mean'):
                    self.score()

    def test_digest_tampering_is_rejected(self):
        entry = self.episode()
        (self.folder / entry['path']).write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError, 'SHA-256 mismatch'):
            self.score()

    def test_path_order_and_cached_entries_are_rejected(self):
        for change in ({'path': '../episode-0000.json.gz'}, {'cached': True}):
            with self.subTest(change=change):
                self.rollout['episodes'] = []
                self.episode().update(change)
                with self.assertRaisesRegex(RuntimeError, 'not the committed batch order'):
                    self.score()

    def test_failed_careers_without_times_are_excluded(self):
        self.episode(None, None, terminal={'status': 'failed'})
        self.episode()
        score = self.score()
        self.assertEqual((score['selected_count'], score['eligible_count']), (1, 1))

    def test_empty_or_non_same_race_batch_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'does not contain same-race careers'):
            self.score()
        self.episode()
        self.rollout['head_to_head'] = False
        with self.assertRaisesRegex(RuntimeError, 'does not contain same-race careers'):
            self.score()

    def test_all_unfinished_careers_cannot_produce_a_score(self):
        self.episode(None, None, terminal={'status': 'failed'})
        with self.assertRaisesRegex(RuntimeError, 'no verified same-race careers'):
            self.score()

    def test_malformed_finished_terminal_with_missing_both_clocks_is_rejected(self):
        self.episode(None, None, terminal={'status': 'ok', 'mean_raw_seconds': 117.3,
                                          'samples': [{'raw_seconds': 117.3} for _ in range(35)]})
        self.episode()
        with self.assertRaisesRegex(RuntimeError, 'lacks a verified no-rival terminal mean'):
            self.score()


class ParentAttributionTests(unittest.TestCase):
    episode = PreferredTrainingScoreTests.episode

    def setUp(self):
        PreferredTrainingScoreTests.setUp(self)
        self.root = Path(self.temp.name)
        (self.root / 'work').mkdir()
        self.build_round(1)

    @staticmethod
    def write_json(path, value):
        Path(path).write_bytes(room.json_bytes(value))

    def build_round(self, number, *, models=None, player=117.2):
        folder = self.root / f'train-{number}'
        folder.mkdir()
        self.folder = folder / 'batch-0001'
        self.folder.mkdir()
        parent_path = folder / 'parent.npz'
        if models is None:
            parent_path.write_bytes(b'parent')
            parent = room.artifact(parent_path)
        else:
            parent = models['current']
        child_path = folder / 'child.npz'
        child_path.write_bytes(f'child-{number}'.encode())
        child = room.artifact(child_path)
        self.rollout = {'directory': 'batch-0001', 'head_to_head': True, 'episodes': [],
                        'checkpoint_sha256': parent['sha256']}
        self.episode(player=player)
        self.frozen = dict(input_weight_sha256=parent['sha256'], start_checkpoint_sha256=parent['sha256'],
                           input_parameter_sha256='same-parameters', start_parameter_sha256='same-parameters')
        self.report = dict(start_weight_sha256=parent['sha256'], start_weight_readback_sha256=parent['sha256'],
                           input_parameter_sha256='same-parameters', start_parameter_sha256='same-parameters',
                           start_checkpoint_sha256=parent['sha256'], checkpoint_sha256=child['sha256'],
                           pool_snapshot=self.frozen, optimizer={}, update_device={},
                           batches=[dict(parent_weight_sha256=parent['sha256'], rollout=self.rollout)])
        report_path, freeze_path = folder / 'report.json', folder / 'freeze.json'
        self.write_json(report_path, self.report)
        self.write_json(freeze_path, self.frozen)
        self.trained = dict(checkpoint=child, report=room.artifact(report_path), freeze=room.artifact(freeze_path),
                            exit_code=0, timing=dict(group='train', started_utc='2026-01-01T00:00:00Z',
                                                     finished_utc='2026-01-01T00:00:01Z', wall_seconds=1.0))
        success = folder / 'trainer-success.json'
        self.write_json(success, self.trained)
        self.state = dict(config=dict(train_preferred_score=True, skip_luna=True, holdout_seeds=[],
                                     min_free_bytes=0, min_c_free_bytes=0, min_e_free_bytes=0,
                                     episodes_per_batch=1, train_seed_end=1000,
                                     reference_profile=dict(identity=dict(character='synthetic', costume='test',
                                                                         rank='test', score=0))),
                          pending=dict(parent=parent, trained=room.artifact(success), round=number,
                                       phase='trained', attempt=str(folder), seed_start=number, seed_end=number + 1,
                                       release={}), release={}, panel=None, current=parent,
                          previous=models['previous'] if models else None,
                          best=models['best'] if models else None, baseline=None, next_seed=number,
                          rounds_completed=number - 1, status='ready', report=None)

    def evaluate(self):
        with patch.object(room, 'new_attempt', side_effect=lambda root, label:
                          Path(tempfile.mkdtemp(prefix=label, dir=self.root / 'work'))), \
             patch.object(room, 'atomic_json', side_effect=self.write_json), redirect_stdout(StringIO()):
            return room.score_from_training_preferred(self.root, self.state, self.trained,
                                                       self.report, self.frozen, [])

    def test_parent_is_measured_child_is_only_next_training_checkpoint(self):
        output, result, models, _ = self.evaluate()
        parent, child = self.state['pending']['parent'], self.trained['checkpoint']
        self.assertIsNone(result['current'])
        self.assertEqual(result['previous']['checkpoint_sha256'], parent['sha256'])
        self.assertTrue((output / f'evaluation-{parent["sha256"]}.json').is_file())
        self.assertFalse((output / f'evaluation-{child["sha256"]}.json').exists())
        self.assertEqual(models['current'], dict(child, evaluation=None, measurement_status='unmeasured'))
        self.assertEqual(models['best'], models['previous'])
        self.assertEqual(models['best']['sha256'], parent['sha256'])
        self.assertEqual(result['score_subject'], 'rollout_parent')
        self.assertEqual(result['current_checkpoint'], child)
        self.assertEqual(result['previous']['summary']['measurement'], result['measurement'])
        self.assertIsNotNone(room._stored_preferred(models['previous']))

    def test_legacy_preferred_child_score_cannot_win(self):
        legacy = self.root / 'legacy.json'
        self.write_json(legacy, dict(score_source=room.SCORE_SOURCE, checkpoint=self.trained['checkpoint']['path'],
                                    checkpoint_sha256=self.trained['checkpoint']['sha256'],
                                    summary=dict(train_preferred=dict(mean_raw_seconds=1.0))))
        self.state['best'] = dict(self.trained['checkpoint'], evaluation=room.artifact(legacy))
        self.state['previous'] = self.state['best']
        _, result, models, _ = self.evaluate()
        self.assertIsNone(result['prior_measurement'])
        self.assertEqual(models['best']['sha256'], self.state['pending']['parent']['sha256'])

    def test_correct_contract_attached_to_child_is_rejected(self):
        _, result, _, _ = self.evaluate()
        forged = copy.deepcopy(result['previous'])
        forged.update(checkpoint=self.trained['checkpoint']['path'],
                      checkpoint_sha256=self.trained['checkpoint']['sha256'])
        path = self.root / 'forged.json'
        self.write_json(path, forged)
        with self.assertRaisesRegex(RuntimeError, 'different measured checkpoint'):
            room._stored_preferred(dict(self.trained['checkpoint'], evaluation=room.artifact(path)))

    def test_parent_parameter_mismatch_is_rejected_before_publishing(self):
        self.report['start_parameter_sha256'] = 'different-parameters'
        self.write_json(self.trained['report']['path'], self.report)
        self.trained['report'] = room.artifact(self.trained['report']['path'])
        success = self.state['pending']['trained']['path']
        self.write_json(success, self.trained)
        self.state['pending']['trained'] = room.artifact(success)
        with self.assertRaisesRegex(RuntimeError, 'measured parent parameters'):
            self.evaluate()
        self.assertEqual(list((self.root / 'work').iterdir()), [])

    def test_previous_is_former_measured_parent_and_slower_round_keeps_incumbent(self):
        _, first, models, _ = self.evaluate()
        self.build_round(2, models=models, player=118.0)
        _, second, next_models, _ = self.evaluate()
        self.assertEqual(second['prior_measurement'], first['previous'])
        self.assertEqual(next_models['best'], models['best'])
        self.assertEqual(second['previous']['checkpoint_sha256'], models['current']['sha256'])
        self.assertNotEqual(next_models['best']['sha256'], self.trained['checkpoint']['sha256'])

    def test_faster_measured_parent_wins_and_ties_keep_incumbent(self):
        for player, keeps_incumbent in ((117.2, True), (116.0, False)):
            with self.subTest(player=player):
                _, first, models, _ = self.evaluate()
                # Each case gets a unique number and keeps old sealed artifacts intact.
                number = len(list(self.root.glob('train-*'))) + 1
                self.build_round(number, models=models, player=player)
                _, result, next_models, _ = self.evaluate()
                expected = models['best'] if keeps_incumbent else next_models['previous']
                self.assertEqual(next_models['best'], expected)

    def run_synthetic_round(self, *, preferred=True):
        self.state['config']['train_preferred_score'] = preferred
        self.saved = []
        with ExitStack() as stack:
            for name, replacement in dict(validate_plan=lambda config: None, verify_freeze=lambda config: None,
                                          validate_pending=lambda *args: None, release_assets=lambda release: None,
                                          archive_boundary=lambda *args: {}, acl_tree=lambda *args: None,
                                          emit_coordinator_timing=lambda *args: None).items():
                stack.enter_context(patch.object(room, name, side_effect=replacement))
            stack.enter_context(patch.object(room, 'save_state', side_effect=lambda root, state:
                                             self.saved.append(copy.deepcopy(state))))
            stack.enter_context(patch.object(room, 'train_phase', return_value=(self.trained, self.report, self.frozen)))
            stack.enter_context(patch.object(room, 'new_attempt', side_effect=lambda root, label:
                                             Path(tempfile.mkdtemp(prefix=label, dir=self.root / 'work'))))
            stack.enter_context(patch.object(room, 'atomic_json', side_effect=self.write_json))
            if not preferred:
                unmeasured = dict(self.trained['checkpoint'], evaluation=None, measurement_status='unmeasured')
                stack.enter_context(patch.object(room, 'evaluate_phase', return_value=(self.root / 'work',
                    dict(training={}, current={}), dict(current=unmeasured, baseline=None, previous=None, best=None), None)))
            stack.enter_context(redirect_stdout(StringIO()))
            return room.run_rounds(self.root, self.state, 1)

    def test_round_commit_keeps_child_and_verifier_accepts_measured_parent(self):
        committed = self.run_synthetic_round()
        self.assertIsNone(committed['pending'])
        self.assertEqual(committed['current']['sha256'], self.trained['checkpoint']['sha256'])
        self.assertIsNone(committed['current']['evaluation'])
        with patch.object(room, 'release_assets'), patch.object(room, 'room_npz'):
            report, receipt = room.verify_committed_artifacts(committed)
        self.assertIsNone(report['current'])
        self.assertEqual(report['previous']['checkpoint_sha256'], committed['previous']['sha256'])
        self.assertEqual(committed['head_to_head'], report['previous']['head_to_head'])
        self.assertEqual(receipt['checkpoint']['sha256'], committed['current']['sha256'])

    def test_commit_verifier_rejects_child_evaluation_and_changed_child(self):
        committed = self.run_synthetic_round()
        for mutation in ('evaluation', 'checkpoint'):
            with self.subTest(mutation=mutation):
                bad = copy.deepcopy(committed)
                if mutation == 'evaluation':
                    bad['current']['evaluation'] = bad['previous']['evaluation']
                else:
                    bad['current'] = bad['previous']
                with patch.object(room, 'release_assets'), patch.object(room, 'room_npz'):
                    with self.assertRaises(RuntimeError):
                        room.verify_committed_artifacts(bad)

    def test_eval_mode_still_requires_non_null_evaluations(self):
        with self.assertRaisesRegex(RuntimeError, 'Evaluated reference lacks an evaluation'):
            self.run_synthetic_round(preferred=False)

    def test_no_holdout_or_best_of_three_claim_is_made(self):
        _, result, _, _ = self.evaluate()
        evaluation = result['previous']
        self.assertIsNone(evaluation['collection'])
        self.assertFalse(evaluation['summary']['complete_panel'])
        for section in (evaluation['summary'], evaluation['head_to_head']):
            self.assertFalse(any('best_of_three' in key for key in section))

    def test_declared_trained_without_complete_attempt_and_receipt_never_retrains(self):
        for mutation in ('absent_attempt', 'null_attempt', 'missing_receipt', 'null_receipt',
                         'wrong_receipt_path', 'missing_receipt_file', 'training_with_receipt_no_attempt'):
            with self.subTest(mutation=mutation):
                state = copy.deepcopy(self.state)
                pending = state['pending']
                if mutation == 'absent_attempt':
                    pending.pop('attempt')
                elif mutation in ('null_attempt', 'training_with_receipt_no_attempt'):
                    pending['attempt'] = None
                    if mutation == 'training_with_receipt_no_attempt':
                        pending['phase'] = 'training'
                elif mutation == 'missing_receipt':
                    pending.pop('trained')
                elif mutation == 'null_receipt':
                    pending['trained'] = None
                elif mutation == 'wrong_receipt_path':
                    pending['trained'] = self.trained['report']
                else:
                    pending['attempt'] = str(self.root / 'absent-attempt')
                    pending['trained']['path'] = str(self.root / 'absent-attempt' / 'trainer-success.json')
                with patch.object(room, 'new_attempt', side_effect=AssertionError('new training forbidden')) as fresh:
                    with self.assertRaises(RuntimeError):
                        room.train_phase(self.root, state)
                    self.assertFalse(fresh.called)
                    with self.assertRaises(RuntimeError):
                        room.validate_pending(self.root, state, None)

    def test_interrupted_training_can_reuse_uncommitted_success_receipt(self):
        self.state['pending']['phase'] = 'training'
        self.state['pending']['trained'] = None
        verified = {key: self.trained[key] for key in ('checkpoint', 'report', 'freeze')}
        with patch.object(room, 'verify_training', return_value=(verified, self.report, self.frozen)), \
             patch.object(room, 'save_state') as save, patch.object(room, 'new_attempt') as fresh:
            trained, _, _ = room.train_phase(self.root, self.state)
        self.assertEqual(trained, self.trained)
        self.assertEqual(self.state['pending']['phase'], 'trained')
        self.assertEqual(self.state['pending']['trained'], room.artifact(self.root / 'train-1/trainer-success.json'))
        save.assert_called_once()
        fresh.assert_not_called()

    def test_non_trained_round_without_receipt_keeps_original_retry_branch(self):
        self.state['pending'].update(phase='training', attempt=None, trained=None)
        with patch.object(room, 'new_attempt', side_effect=LookupError('original retry branch')):
            with self.assertRaisesRegex(LookupError, 'original retry branch'):
                room.train_phase(self.root, self.state)


if __name__ == '__main__':
    unittest.main()
