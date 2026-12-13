"""Exploratory turn-10-specific selection using existing TRAIN activation vectors."""
import hashlib
import json
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from diagnostic_lib import ROOT, cv_grid, fit, load, metrics, representation, transform


with threadpool_limits(limits=1):
    data, metadata, spec = load()
    y, folds = data['y'], data['folds']
    grid = [*spec['expanded_grid'], 100.0, 1000.0, 10000.0]
    recipes = ['standardized', 'delta_pca8']
    scores, choices, arrays = [], [], {}
    for recipe in recipes:
        x, base = representation(data, 10, recipe)
        p = np.full(len(y), np.nan)
        for outer in sorted(set(folds)):
            training, evaluation = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
            inner = np.full(len(training), -1)
            splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=1000 + int(outer))
            for k, (_, v) in enumerate(splitter.split(np.zeros(len(training)), y[training])):
                inner[v] = k
            candidates, _ = cv_grid(x[training], y[training], inner, grid, base)
            chosen = min(candidates, key=lambda r: r['log_loss'])
            a, b = transform(x[training], x[evaluation], base)
            p[evaluation], info = fit(a, y[training], b, chosen['c'])
            choices.append({'recipe': recipe, 'outer_fold': int(outer), 'selected_c': chosen['c'],
                            'inner_log_loss': chosen['log_loss'],
                            'inner_candidates': [{k: r[k] for k in ['c', 'failure_auc', 'log_loss']}
                                                 for r in candidates],
                            'training_tasks': len(training), 'evaluation_tasks': len(evaluation),
                            'evaluation_task_ids': [metadata[i]['task_id'] for i in evaluation],
                            'outer_metrics': metrics(y[evaluation], p[evaluation]), **info})
        assert np.isfinite(p).all()
        arrays[recipe] = p
        scores.append({'recipe': recipe, **metrics(y, p), 'mean_fold_auc': float(np.mean([
            metrics(y[folds == k], p[folds == k])['failure_auc'] for k in sorted(set(folds))]))})
    # Fixed-grid weaker-penalty control at the original primary checkpoint.
    weaker, _ = cv_grid(data['X_5'], y, folds, [.01, .1, 1., 10., 100., 1000., 10000.])
    report = {'status': 'complete', 'selection_checkpoint': 10,
              'purpose': 'TRAIN-only exploratory secondary analysis; original turn5 primary and frozen fit unchanged.',
              'grid': grid, 'outer_folds': 4, 'inner_folds': 3, 'recipes': recipes,
              'delta_definition': 'turn10 pre_gen minus turn1 pre_gen; train-only standardization and PCA8',
              'scores': scores, 'outer_choices': choices,
              'turn5_weaker_regularization_control': [
                  {k: r[k] for k in ['c', 'failure_auc', 'log_loss', 'mean_train_accuracy']}
                  for r in weaker],
              'test_tasks_used': 0, 'gpu_compute_started': False, 'created_epoch': time.time()}
    np.savez_compressed(ROOT / 'turn10-oof-predictions.npz', **arrays)
    (ROOT / 'turn10-selection-results.json').write_text(json.dumps(report, indent=2) + '\n')
    assert hashlib.sha256((ROOT / 'dataset.npz').read_bytes()).hexdigest() == spec['dataset_sha256']
    original = ROOT.parent / 'qwen4-replay80-cv90-20261212/frozen-probe/manifest.json'
    assert hashlib.sha256(original.read_bytes()).hexdigest() == spec['original_probe_sha256']
    inventory = {f.name: {'sha256': hashlib.sha256(f.read_bytes()).hexdigest(), 'bytes': f.stat().st_size}
                 for f in sorted(ROOT.iterdir()) if f.is_file() and f.name != 'artifact-inventory.json'}
    (ROOT / 'artifact-inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(json.dumps({'turn10_scores': scores,
                      'turn5_weaker_regularization_control': report['turn5_weaker_regularization_control'],
                      'test_tasks_used': 0, 'gpu_compute_started': False}, indent=2))
