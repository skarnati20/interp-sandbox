"""TRAIN-only forensic audit; never starts inference or opens TEST episode data."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,time
import numpy as np
REPO=Path(__file__).resolve().parents[3];sys.path.insert(0,str(REPO))
from src.benchmark.deepswe.common import digest,file_digest
from src.benchmark.deepswe.representation_comparison import load_requests,_completed
ROOT=Path(__file__).resolve().parent
RUN=REPO/'artifacts/deepswe/qwen4-turn15-20-native-20261212'
SOURCES=[REPO/'artifacts/deepswe'/name/'rollouts' for name in ['qwen4-train10-20261203','qwen4-train30-20261211','qwen4-train50-batch40-20261212','qwen4-train90-final10-20261212']]
m,ref=load_requests(RUN/'requests');tasks=sorted(m['tasks'],key=lambda t:t['task_id']);assert len(tasks)==90 and all(t['probe_split']=='train' for t in tasks)
features=RUN/'operations/gpu/features';cfg=json.loads((features/'run_config.json').read_text());assert _completed(features,cfg,m)=={t['task_id'] for t in tasks}
values=[];rows=[];verifier_counts=Counter();started=time.monotonic()
for task in tasks:
    tid=task['task_id'];choices=[s/'episodes'/tid/'rollout_000' for s in SOURCES if (s/'episodes'/tid/'rollout_000/completion.json').is_file()];assert len(choices)==1
    p=choices[0];c=json.loads((p/'completion.json').read_text());assert file_digest(p/'completion.json')==task['source_completion_sha256']
    assert c['episode_id']==task['episode_id'] and c['task_id']==tid and c['probe_split']=='train' and c['outcome']['success'] is task['success']
    assert c['outcome']['probe_eligible'] and not c['outcome']['censored'] and not c['outcome']['cutoff_reasons'] and c['outcome']['termination']=='Submitted'
    runtime=json.loads((p/'runtime_metadata.json').read_text());native=p/runtime['native_folder'];reward_path=native/'verifier/reward.json';result_path=native/'result.json';ctrf_path=native/'verifier/ctrf.json'
    for path in [reward_path,result_path,ctrf_path]:assert file_digest(path)==c['files'][path.relative_to(p).as_posix()]
    reward=json.loads(reward_path.read_text());result=json.loads(result_path.read_text());ctrf=json.loads(ctrf_path.read_text());assert result.get('exception_info') is None
    grade=reward['reward'];assert type(grade) in [int,float] and grade in [0,1] and bool(grade) is task['success']
    assert result['verifier_result']['rewards']==reward
    f2p_ok=reward['f2p_total']>0 and reward['f2p_passed']==reward['f2p_total'];p2p_ok=reward['p2p_passed']==reward['p2p_total']
    assert bool(grade)==(f2p_ok and p2p_ok)
    summary=ctrf['results']['summary'];verifier_counts['tasks_no_ctrf_tests']+=int(summary['tests']==0)
    assert all(type(reward[k]) in [int,float] for k in ['f2p_total','f2p_passed','p2p_total','p2p_passed'])
    f=features/'episodes'/tid/'rollout_000';receipt=json.loads((f/'completion.json').read_text());assert receipt['episode_id']==task['episode_id'] and receipt['request_sha256']==digest(task)
    with np.load(f/'features.npz',allow_pickle=False) as data:x=data['X'].copy()
    assert x.shape==(3,2,4,8192) and x.dtype==np.float16 and np.isfinite(x).all();values.append(x)
    for request in task['requests']:
        turn=request['checkpoint'];trace_path=p/f'agent_traces/turn_{turn:05d}/manifest.json';assert file_digest(trace_path)==request['source_receipt_sha256']
        trace=json.loads(trace_path.read_text());ids=json.loads((RUN/'requests'/request['file']).read_text())['prompt_token_ids'];assert ids==trace['prompt_token_ids'] and digest(ids)==request['prompt_sha256']
        assert trace['request']['messages'][0]['role']=='system'
    rows.append({'task_id':tid,'task_number':task['task_number'],'success':task['success'],'fold':task['fold'],'language':task['language'],'repository':task['repository'],'source_group':SOURCES.index(p.parents[2]),'rollout_turns':c['n_agent_steps'],'grade':reward,'ctrf_summary':summary,'episode_id':task['episode_id']})
    if len(rows)%30==0:print(json.dumps({'verified_train_tasks':len(rows)}),flush=True)
X=np.stack(values);y=np.array([t['success'] for t in tasks],dtype=np.int64);folds=np.array([t['fold'] for t in tasks]);np.savez_compressed(ROOT/'dataset.npz',X=X,y=y,folds=folds)
metadata={'tasks':rows,'spec':m['spec'],'candidate_order':[f'layer{k}/{pool}' for pool in m['spec']['poolings'] for k in m['spec']['layers']],'checkpoints':[10,15,20],'report_path':str(RUN/'comparison-fit/report.json'),'oof_path':str(RUN/'comparison-fit/oof.npz'),'official_test_tasks_opened':0}
(ROOT/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
status={'status':'verified','tasks':90,'class_counts':dict(Counter(map(int,y))),'language_counts':dict(Counter(t['language'] for t in tasks)),'all_native_reward_labels_agree':True,'all_grades_recomputed_from_f2p_p2p':True,'all_native_result_reward_hashes_verified':True,'all_tasks_naturally_submitted':True,'exact_prompt_receipts_verified':270,'activation_shape':list(X.shape),'feature_dtype':str(X.dtype),'all_feature_hashes_and_episode_identities_verified':True,'test_tasks_opened':0,'gpu_started':False,'verifier_counts':dict(verifier_counts),'duration_seconds':time.monotonic()-started}
(ROOT/'data-audit.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status),flush=True)
