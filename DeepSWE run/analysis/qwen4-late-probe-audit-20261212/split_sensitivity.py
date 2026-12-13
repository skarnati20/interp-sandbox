"""TRAIN-only split sensitivity; original folds and reported results remain unchanged."""
import json,time
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from audit_lib import ROOT,load,nested,stratified
x,y,original,m=load();records=[];started=time.monotonic();assert np.array_equal(original,stratified(y,42))
with threadpool_limits(limits=1):
    for seed in range(10):
        folds=stratified(y,seed)
        for t,turn in enumerate(m['checkpoints']):
            _,r=nested(x[:,t],y,folds,m['spec'],m['candidate_order']);records.append({'seed':seed,'turn':turn,**r['scores'],'selected_candidates':dict(Counter(c['candidate'] for c in r['choices']))})
        (ROOT/'sensitivity-progress.json').write_text(json.dumps({'completed_seeds':seed+1,'planned_seeds':10,'elapsed_seconds':time.monotonic()-started})+'\n');print(json.dumps({'completed_seed':seed}),flush=True)
    result=[]
    for turn in m['checkpoints']:
        a=np.array([r['auc'] for r in records if r['turn']==turn]);loss=np.array([r['log_loss'] for r in records if r['turn']==turn]);result.append({'turn':turn,'mean_auc':float(a.mean()),'median_auc':float(np.median(a)),'auc_min_max':[float(a.min()),float(a.max())],'auc_sd_across_correlated_resplits':float(a.std()),'fraction_auc_below_half':float(np.mean(a<.5)),'mean_log_loss':float(loss.mean())})
    out={'status':'complete','seeds':list(range(10)),'full_nested_selection':True,'results':records,'summary':result,'official_test_tasks_used':0,'original_folds_preserved':True,'gpu_started':False,'interpretation':'Same90TRAIN tasks reused; these are correlated sensitivity checks, not independent replications. Do not select the seed with the best score or replace the frozen evaluation.','duration_seconds':time.monotonic()-started}
    (ROOT/'split-sensitivity.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(result),flush=True)
