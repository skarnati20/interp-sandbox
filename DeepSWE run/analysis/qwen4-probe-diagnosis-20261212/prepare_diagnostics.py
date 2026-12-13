"""Freeze TRAIN-only diagnostic inputs; preserve the original frozen experiment."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'qwen4-replay80-cv90-20261212'
sys.path.insert(0,str(SOURCE/'source/deepswe-bundle'))
from src.benchmark.deepswe.common import digest,file_digest
from src.benchmark.deepswe.forecast import _episode_features,_selected_vector,_verified_episode,_vector_hash
from src.benchmark.deepswe.plans import load_plan,plan_digest,selected_tasks

assert not (ROOT/'dataset.npz').exists()
plan=load_plan(SOURCE/'selection.json')
manifest=json.loads((SOURCE/'frozen-probe/manifest.json').read_text())
assert file_digest(SOURCE/'frozen-probe/manifest.json')=='5e23649f9b2b44a5aac3737ec2bfba04a032ad9d9179c609bdb70afd4ff26b2e'
config=json.loads((SOURCE/'features-train90/run_config.json').read_text())
for name,checksum in manifest['training_inputs'].items():
    assert file_digest(SOURCE/'features-train90'/name)==checksum
tasks=sorted([t for t in selected_tasks(plan) if t['probe_split']=='train'],key=lambda t:t['task_id'])
test_ids={t['task_id'] for t in selected_tasks(plan) if t['probe_split']=='test'}
prefixes={int(turn):{r['task_id']:r for r in info['source_samples']}
          for turn,info in manifest['checkpoint_models'].items()}
features={t:[] for t in (1,5,10)};baselines={t:[] for t in (1,5,10)}
labels=[];metadata=[]
for task in tasks:
    folder=SOURCE/'features-train90/episodes'/task['task_id']/'rollout_000'
    record=_verified_episode(folder,task,plan_digest(plan),digest(config))
    outcome=json.loads((folder/'native_outcome.json').read_text())
    assert record['outcome']['success'] is outcome['success'] and record['outcome']['probe_eligible']
    assert task['task_id'] not in test_ids
    x,rows,layers=_episode_features(folder,record,task,config)
    labels.append(int(record['outcome']['success']))
    metadata.append({'task_id':task['task_id'],'task_number':task['task_number'],'repository':task['repository'],
                     'rollout_turns':record['n_agent_steps'],'source_group':record['training_source_index']})
    for turn in (1,5,10):
        vector,row=_selected_vector(x,rows,layers,layer=32,anchor='pre_gen',checkpoint=turn)
        expected=prefixes[turn][task['task_id']]
        assert _vector_hash(vector)==expected['feature_sha256'] and row['prefix_sha256']==expected['prefix_sha256']
        features[turn].append(vector)
        stats=expected['prefix_statistics']
        baselines[turn].append([stats['generated_tokens'],stats['elapsed_seconds']])
X={t:np.stack(v) for t,v in features.items()}
y=np.asarray(labels,dtype=np.int64)
assert len(y)==90 and int(y.sum())==55
foldmap={task:fold['fold'] for fold in manifest['cross_validation']['folds'] for task in fold['validation_task_ids']}
folds=np.asarray([foldmap[m['task_id']] for m in metadata])
np.savez_compressed(ROOT/'dataset.npz',y=y,folds=folds,**{f'X_{t}':v for t,v in X.items()},
                    **{f'B_{t}':np.asarray(v,dtype=np.float64) for t,v in baselines.items()})
(ROOT/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
spec={'created_epoch':time.time(),'original_probe_sha256':file_digest(SOURCE/'frozen-probe/manifest.json'),
      'original_training_inputs_sha256':manifest['training_inputs_sha256'],'dataset_sha256':file_digest(ROOT/'dataset.npz'),
      'train_tasks':90,'successes':55,'failures':35,'test_tasks_read_or_reassigned':0,
      'primary_checkpoint':5,'comparison_checkpoints':[1,10],'original_grid':[.01,.1,1.,10.],
      'expanded_grid':[1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,.01,.1,1.,10.],
      'split_sensitivity_seeds':[*range(20),42],
      'holdout_policy':'Only the ninety existing TRAIN tasks:72 fit,9 validation,9 internal evaluation. Official twenty TEST unchanged.',
      'nested_cv_policy':'Original four outer task folds;inner three-fold stratified selection on turn5 only;evaluate turns1,5,10 together.',
      'interpretation':'Exploratory TRAIN development diagnostics; preserve original frozen artifacts and do not use results to claim final TEST performance.'}
(ROOT/'experiment-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
audit={'status':'verified','features_shape_per_checkpoint':[90,8192],'feature_dtype':str(X[5].dtype),
       'finite':all(np.isfinite(v).all() for v in X.values()),'unique_vectors':{str(t):len({hashlib.sha256(row.tobytes()).digest() for row in v}) for t,v in X.items()},
       'labels_match_native_outcomes':True,'vectors_match_frozen_fit_hashes':True,'original_fold_assignments_preserved':True,
       'train_tasks':90,'test_outcomes_opened':0,'original_probe_unchanged':True}
(ROOT/'data-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2))
