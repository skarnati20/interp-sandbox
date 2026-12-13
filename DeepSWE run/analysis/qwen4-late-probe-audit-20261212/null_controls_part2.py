"""Conditional null: shuffle labels within the immutable outer folds and refit selection."""
import json,time
import numpy as np
from threadpoolctl import threadpool_limits
from audit_lib import ROOT,load,nested,fit,scores
x,y,folds,m=load();spec=m['spec'];names=m['candidate_order'];random=np.random.default_rng(20261214);records=[];started=time.monotonic();turn=20
original=json.loads(open(m['report_path']).read());observed=next(s['failure_roc_auc'] for s in original['scores'] if s['candidate']=='inner_selected' and s['checkpoint']==turn)
with threadpool_limits(limits=1):
    for permutation in range(32):
        shuffled=y.copy()
        for f in range(4):shuffled[folds==f]=random.permutation(y[folds==f])
        p,report=nested(x[:,2],shuffled,folds,spec,names);records.append({'permutation':permutation,**report['scores'],'mean_train_accuracy':float(np.mean([c['train_accuracy'] for c in report['choices']]))})
        (ROOT/'null2-progress.json').write_text(json.dumps({'completed':len(records),'planned':32,'elapsed_seconds':time.monotonic()-started})+'\n')
        if len(records)%8==0:print(json.dumps({'null_permutations_complete':len(records)}),flush=True)
    a=np.array([r['auc'] for r in records]);lower=(1+int(sum(a<=observed)))/(len(a)+1);upper=(1+int(sum(a>=observed)))/(len(a)+1)
    out={'status':'complete','turn':turn,'full_nested_selection_rerun':True,'permutations':len(records),'seed':20261214,'method':'Permute task labels within each saved outer fold, preserving fold class counts; refit scaling, inner folds, layer/pooling/C selection and outer predictions.','observed_auc':observed,'null_mean_auc':float(a.mean()),'null_auc_5th_95th_percentiles':np.quantile(a,[.05,.95]).tolist(),'lower_tail_monte_carlo_fraction':lower,'upper_tail_monte_carlo_fraction':upper,'two_sided_monte_carlo_fraction':min(1,2*min(lower,upper)),'interpretation':'Exploratory conditional null with limited Monte Carlo resolution; checkpoints were investigated after prior TRAIN results. Not confirmatory evidence or a TEST evaluation.','results':records,'official_test_tasks_used':0,'gpu_started':False,'duration_seconds':time.monotonic()-started}
    (ROOT/'null-controls-part2.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='results'}),flush=True)
