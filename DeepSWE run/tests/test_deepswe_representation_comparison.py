"""CPU extraction, immutable TRAIN requests, bounded replay and nested-fold checks."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.benchmark.deepswe.common import atomic_json, digest, file_digest
from src.benchmark.deepswe.qwen4 import REPRESENTATION, profile_identity
from src.benchmark.deepswe.representation_comparison import (
    PURPOSE, capacity_comparison, fit_comparison, load_requests, prepare_comparison, replay_comparison, validate_spec)
from src.bizagent_inference.qwen4 import Qwen4ReplayEngine

ROOT = Path(__file__).resolve().parents[1]


def spec():
    return json.loads((ROOT / 'configs/deepswe/comparison.qwen4_fp8.json').read_text())


class Config(SimpleNamespace):
    def to_json_string(self):
        return json.dumps(vars(self))


class TinyModel(torch.nn.Module):
    """Small torch fixture for hook indexing/pooling; not a real Qwen4 architecture."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(4)
        self.config = Config(model_type='qwen4_moe_text', hidden_size=4, hc_count=4, max_position_embeddings=128)
        self.embedding = torch.nn.Embedding(128, 16)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False) for _ in range(40)])
        self.last_layer_reached = None

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, **_kwargs):
        state = self.embedding(input_ids)
        for i, layer in enumerate(self.layers):
            self.last_layer_reached = i
            state = layer(state) + state
        return state


class TestPooledExtraction(unittest.TestCase):
    def test_single_pass_pooling_matches_full_forward_and_preserves_original_last_token(self):
        torch.set_num_threads(1)
        model = TinyModel()
        config = {'model': 'fixture', 'model_revision': 'fixture', 'tokenizer': 'fixture',
                  'tokenizer_revision': 'fixture', 'layer_ids': [32], 'anchors': ['pre_gen'],
                  'context_limit': 128, 'representation': REPRESENTATION}
        engine = Qwen4ReplayEngine(model, config, test_mode=True)
        for count in (1, 13, 45):
            ids = list(range(count))
            states = {}
            handles = [model.layers[k].register_forward_hook(
                lambda _m, _i, state, k=k: states.update({k: state.detach().clone()})) for k in spec()['layers']]
            try:
                with torch.inference_mode():
                    model(input_ids=torch.tensor([ids]))
            finally:
                for h in handles:
                    h.remove()
            actual = engine.extract_pre_generation_pooled(ids, layer_ids=spec()['layers'], poolings=spec()['poolings'])
            self.assertEqual(actual.shape, (2, 4, 16))
            self.assertEqual(model.last_layer_reached, 39)
            for k, layer in enumerate(spec()['layers']):
                np.testing.assert_array_equal(actual[0, k], states[layer][0, -1].half().numpy())
                np.testing.assert_array_equal(actual[1, k], states[layer][0, -32:].float().mean(0).half().numpy())
            np.testing.assert_array_equal(engine.extract_pre_generation(ids)[0, 0], actual[0, 2])
            self.assertEqual(model.last_layer_reached, 32)
            self.assertTrue(all(not b._forward_hooks for b in model.layers))
        with self.assertRaises(ValueError):
            engine.extract_pre_generation_pooled([1], layer_ids=[40], poolings=['last_token'])
        with self.assertRaises(ValueError):
            engine.extract_pre_generation_pooled([1], layer_ids=[32], poolings=['future_tokens'])
        model.layers[20].register_forward_hook(lambda *_: (_ for _ in ()).throw(RuntimeError('fixture failure')))
        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            engine.extract_pre_generation_pooled([1], layer_ids=[8, 32], poolings=['last_token'])
        self.assertFalse(model.layers[8]._forward_hooks)
        self.assertFalse(model.layers[32]._forward_hooks)


def package_fixture(root, count=16, *, later=False):
    package = root / 'requests'
    package.mkdir()
    settings = json.loads((ROOT / 'configs/deepswe/collection.experiment.qwen4_fp8.vllm.json').read_text())['model']
    rng = np.random.default_rng(7)
    all_values = np.zeros((count, 3, 8192), dtype=np.float16)
    all_values[:, :, :8] = rng.normal(size=(count, 3, 8))
    reference = all_values[:, :1] if later else all_values
    turns = (10, 15, 20) if later else (1, 5, 10)
    tasks = []
    for i in range(count):
        task = {'task_id': f'fixture-{i:02d}', 'task_number': i + 1, 'repository': 'fixture',
                'probe_split': 'train', 'rollout_k': 0, 'episode_id': f'episode-{i}',
                'success': bool(i % 2), 'fold': i // 2 % 4, 'requests': []}
        for turn in turns:
            relative = f"prompts/{task['task_id']}/{turn:05d}.json"
            ids = [i + 1, turn]
            atomic_json(package / relative, {'prompt_token_ids': ids})
            task['requests'].append({'checkpoint': turn, 'file': relative, 'prompt_tokens': 2,
                                     'prompt_sha256': digest(ids), 'prefix_statistics': {
                                         'generated_tokens': (i + 1) * (turn - 1), 'elapsed_seconds': float(turn + i)}})
        tasks.append(task)
    folds = [{'fold': k, 'train_task_ids': [t['task_id'] for t in tasks if t['fold'] != k],
              'validation_task_ids': [t['task_id'] for t in tasks if t['fold'] == k]} for k in range(4)]
    np.savez_compressed(package / 'reference.npz', X=reference)
    settings_spec = json.loads((ROOT / 'configs/deepswe/comparison.qwen4_fp8.turn15-20.json').read_text()) if later else spec()
    settings_spec['c_grid'] = [1e-4, .01]
    manifest = {'schema_version': 1, 'purpose': PURPOSE, 'spec': settings_spec, 'tasks': tasks,
                'folds': folds, 'hidden_size': 8192, 'rollout_model': settings,
                'status': 'ready', 'missing_tasks': [], 'official_test_tasks_used': 0,
                'files': {p.relative_to(package).as_posix(): file_digest(p) for p in package.rglob('*') if p.is_file()}}
    atomic_json(package / 'manifest.json', manifest)
    identity = profile_identity(settings)
    info = {k: identity[k] for k in ('quantization', 'tokenizer_mode', 'tokenizer_source_sha256',
                                    'checkpoint_manifest_sha256', 'profile', 'fp8_kernel_sha256')}
    info.update(model=settings['model'], tokenizer=settings['model'], model_revision=settings['model_revision'],
                resolved_model_revision=settings['model_revision'], tokenizer_revision=settings['model_revision'],
                resolved_tokenizer_revision=settings['model_revision'], context_limit=settings['expected_context_limit'],
                layer_ids=[32], anchors=['pre_gen'], representation=REPRESENTATION, hidden_size=8192,
                base_hidden_size=2048, residual_streams=4, num_hidden_layers=40, test_mode=False)
    if later and settings_spec['qsa_score_query_chunk_size']:
        info['qsa_score_query_chunk_size'] = settings_spec['qsa_score_query_chunk_size']

    class Extractor:
        model_info = info

        def __init__(self):
            self.seen = []
            self.fail_at = None

        def extract_pre_generation_pooled(self, ids, *, layer_ids, poolings):
            self.seen.append(ids)
            if len(self.seen) == self.fail_at:
                raise RuntimeError('interrupted fixture')
            old = all_values[ids[0] - 1, turns.index(ids[1])]
            return np.broadcast_to(old, (len(poolings), len(layer_ids), len(old))).copy()

    return package, manifest, Extractor()


class TestRepresentationComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_spec_is_predeclared_and_invalid_settings_fail(self):
        self.assertEqual(validate_spec(spec())['primary_checkpoint'], 5)
        for change in ({'layers': [8, 32, 40]}, {'layers': [8, 20]}, {'poolings': ['completion_mean']},
                       {'primary_checkpoint': 10}, {'c_grid': [0]}, {'reference_atol': 100}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_spec({**spec(), **change})

    def test_later_capacity_is_required_and_failed_trials_block_batch(self):
        package, manifest, engine = package_fixture(self.root, later=True)
        output = self.root / 'features'
        with self.assertRaisesRegex(ValueError, 'successful capacity report'):
            replay_comparison(package, output, engine)
        self.assertFalse(engine.seen)
        with patch('src.benchmark.deepswe.representation_comparison._cuda_memory', return_value={
                'total_bytes': 100, 'peak_allocated_bytes': 96}):
            capacity = capacity_comparison(package, self.root / 'failed-capacity', engine)
        self.assertEqual(capacity['status'], 'failed')
        self.assertEqual(len(capacity['trials']), 1)
        with self.assertRaisesRegex(ValueError, 'missing, failed'):
            replay_comparison(package, output, engine, capacity_report=self.root / 'failed-capacity/capacity.json')

    def test_later_replay_and_checkpoint_specific_fitting_preserve_tasks_and_controls(self):
        package, manifest, engine = package_fixture(self.root, later=True)
        with patch('src.benchmark.deepswe.representation_comparison._cuda_memory', return_value={
                'total_bytes': 100, 'peak_allocated_bytes': 80}):
            capacity = capacity_comparison(package, self.root / 'capacity', engine)
        self.assertEqual(capacity['status'], 'passed')
        self.assertEqual([t['checkpoint'] for t in capacity['trials']], [10, 15, 20])
        replay_comparison(package, self.root / 'features', engine, capacity_report=self.root / 'capacity/capacity.json')
        fit = fit_comparison(package, self.root / 'fit', features=self.root / 'features')
        self.assertEqual(len(fit['outer_choices']), 12)
        self.assertEqual({r['selection_checkpoint'] for r in fit['outer_choices']}, {10, 15, 20})
        self.assertEqual(fit['class_counts'], {'success': 8, 'failure': 8})
        self.assertEqual(fit['folds'], manifest['folds'])

    def test_later_capacity_reports_numerical_mismatch_before_any_batch(self):
        package, manifest, engine = package_fixture(self.root, later=True)
        original = engine.extract_pre_generation_pooled
        engine.extract_pre_generation_pooled = lambda *a, **kw: original(*a, **kw) + np.float16(1)
        with patch('src.benchmark.deepswe.representation_comparison._cuda_memory', return_value={
                'total_bytes': 100, 'peak_allocated_bytes': 80}):
            capacity = capacity_comparison(package, self.root / 'capacity', engine)
        self.assertEqual(capacity['status'], 'failed')
        self.assertGreater(capacity['trials'][0]['reference_max_abs_error'], .9)
        self.assertGreater(capacity['trials'][0]['reference_mismatched_coordinates'], 0)
        with self.assertRaisesRegex(ValueError, 'missing, failed'):
            replay_comparison(package, self.root / 'features', engine,
                              capacity_report=self.root / 'capacity/capacity.json')
        self.assertEqual(len(engine.seen), 1)

    def test_resume_reuses_tasks_and_changed_inputs_fail(self):
        package, manifest, engine = package_fixture(self.root)
        output = self.root / 'replay'
        engine.fail_at = 5
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            replay_comparison(package, output, engine)
        self.assertEqual(len(list((output / 'episodes').glob('*/rollout_000/completion.json'))), 1)
        engine.fail_at = None
        report = replay_comparison(package, output, engine, resume=True)
        self.assertEqual(report['completed_tasks'], 16)
        self.assertEqual(report['forward_passes_executed'], 45)
        self.assertEqual(replay_comparison(package, output, engine, resume=True)['forward_passes_executed'], 0)
        first = package / manifest['tasks'][0]['requests'][0]['file']
        first.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            load_requests(package)

    def test_reference_parity_failure_is_not_committed_and_test_task_is_rejected(self):
        package, manifest, engine = package_fixture(self.root)
        original = engine.extract_pre_generation_pooled
        engine.extract_pre_generation_pooled = lambda *a, **kw: original(*a, **kw) + np.float16(1)
        output = self.root / 'wrong'
        with self.assertRaisesRegex(ValueError, 'activation mismatch'):
            replay_comparison(package, output, engine)
        self.assertFalse(list((output / 'episodes').glob('*/rollout_000/completion.json')))
        manifest['tasks'][0]['probe_split'] = 'test'
        atomic_json(package / 'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'only the frozen TRAIN'):
            load_requests(package)

    def test_changed_resume_package_blocks_model_loading(self):
        from scripts.compare_deepswe_representations import main
        package, manifest, engine = package_fixture(self.root)
        output = self.root / 'features'
        replay_comparison(package, output, engine)
        manifest['spec']['c_grid'] = [1e-6, .01]
        atomic_json(package / 'manifest.json', manifest)
        with patch('scripts.compare_deepswe_representations.load_replay_engine') as load:
            with self.assertRaisesRegex(ValueError, 'identical request package'):
                main(['replay', '--requests', str(package), '--service_config', '/not-opened',
                      '--output_dir', str(output), '--resume'])
            load.assert_not_called()

    def test_missing_prompts_keep_fold_and_fail_before_loading_a_model(self):
        from scripts.compare_deepswe_representations import main
        package, manifest, _ = package_fixture(self.root)
        task = manifest['tasks'][0]
        task['requests'] = []
        manifest.update(status='incomplete', missing_tasks=[task['task_id']])
        atomic_json(package / 'manifest.json', manifest)
        with patch('scripts.compare_deepswe_representations.load_replay_engine') as load:
            with self.assertRaisesRegex(ValueError, 'assignments retained'):
                main(['replay', '--requests', str(package), '--service_config', '/not-opened',
                      '--output_dir', str(self.root / 'out')])
            load.assert_not_called()
        parsed, _ = load_requests(package, require_complete=False)
        self.assertEqual(parsed['tasks'][0]['fold'], task['fold'])

    def test_nested_fit_is_task_disjoint_and_reordered_collections_agree(self):
        package, manifest, engine = package_fixture(self.root)
        features = self.root / 'features'
        replay_comparison(package, features, engine)
        first = fit_comparison(package, self.root / 'fit-first', features=features)
        self.assertEqual(first['class_counts'], {'success': 8, 'failure': 8})
        self.assertEqual(len(first['scores']), 36)  # Eight activations, two scalar baselines, selected, prior; three turns.
        seen = []
        for choice in first['outer_choices']:
            self.assertFalse(set(choice['training_task_ids']) & set(choice['evaluation_task_ids']))
            seen.extend(choice['evaluation_task_ids'])
        self.assertEqual(len(seen), len(set(seen)))
        manifest['tasks'].reverse()
        with np.load(package / 'reference.npz', allow_pickle=False) as f:
            values = f['X'][::-1].copy()
        np.savez_compressed(package / 'reference.npz', X=values)
        manifest['files']['reference.npz'] = file_digest(package / 'reference.npz')
        atomic_json(package / 'manifest.json', manifest)
        # Rebind only the package stamp in the fixture, retaining all task/feature receipts.
        config_path = features / 'run_config.json'
        config = json.loads(config_path.read_text())
        config['package_sha256'] = file_digest(package / 'manifest.json')
        atomic_json(config_path, config)
        for path in (features / 'episodes').glob('*/rollout_000/completion.json'):
            row = json.loads(path.read_text()); row['config_sha256'] = digest(config); atomic_json(path, row)
        second = fit_comparison(package, self.root / 'fit-second', features=features)
        for a, b in zip(first['scores'], second['scores']):
            self.assertAlmostEqual(a['log_loss'], b['log_loss'], places=6)
        missing = features / 'episodes' / manifest['tasks'][0]['task_id'] / 'rollout_000'
        missing.rename(self.root / 'temporarily-missing')
        with self.assertRaisesRegex(ValueError, 'original tasks/folds retained'):
            fit_comparison(package, self.root / 'fit-missing', features=features)


class TestComparisonPreparation(unittest.TestCase):
    def test_native_receipts_are_reused_and_test_episode_contents_are_never_opened(self):
        from tests import test_deepswe_token_replay as fixture
        from src.benchmark.deepswe.forecast import freeze_probe
        from src.benchmark.deepswe.token_replay import replay_collection
        from src.benchmark.deepswe.plans import selected_tasks
        base = fixture.TestTokenReplay()
        base.setUp()
        self.addCleanup(base.doCleanups)
        raw, config = base.raw('train')
        train = [t for t in selected_tasks(base.plan) if t['probe_split'] == 'train']
        for i, task in enumerate(train):
            base.publish(raw, config, task, 10, bool(i % 2))
        features = base.root / 'reference'
        engine, _ = base.replay_engine()
        replay_collection(raw, features, engine)
        frozen = base.root / 'frozen'
        freeze_probe(fixture.PLAN, features, frozen, layer=32, anchor='pre_gen', checkpoints=(1, 5, 10),
                     cross_validation={'folds': 4, 'seed': 42, 'c_grid': [.01],
                                       'primary_checkpoint': 5, 'selection_metric': 'task_weighted_log_loss'})
        held_out = next(t for t in selected_tasks(base.plan) if t['probe_split'] == 'test')
        forbidden = raw / 'episodes' / held_out['task_id'] / 'rollout_000'
        forbidden.mkdir(parents=True)
        (forbidden / 'completion.json').write_text('MUST NEVER BE PARSED')
        # The native fixture is the older Qwen protocol; all receipt and fold checks stay real.
        with patch('src.benchmark.deepswe.representation_comparison.is_qwen4', return_value=True):
            result = prepare_comparison(frozen, features, [raw], spec(), base.root / 'comparison')
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(len(result['tasks']), len(train))
        self.assertEqual(sum(len(t['requests']) for t in result['tasks']), len(train) * 3)
        self.assertTrue(all(t['probe_split'] == 'train' for t in result['tasks']))


if __name__ == '__main__':
    unittest.main()
