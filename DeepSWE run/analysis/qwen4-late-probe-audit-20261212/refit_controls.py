"""Metric polarity, independent full refits, synthetic controls and representation diagnostics."""
import sys,json,time
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score,log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from audit_lib import ROOT,load,fit,scores,nested,stratified
sys.path.insert(0,str(ROOT.parents[1]))
from src.probe.probes.linear_probe import LinearProbe
from src.store import ActivationDataset
from src.benchmark.deepswe.cross_validation import _metrics
import pandas as pd
x,y,folds,m=load();spec=m['spec'];names=m['candidate_order'];original=json.loads(open(m['report_path']).read());stored=np.load(m['oof_path']);refits=[];started=time.monotonic()
with threadpool_limits(limits=1):
    for t,turn in enumerate(m['checkpoints']):
        p,report=nested(x[:,t],y,folds,spec,names);old=stored['inner_selected'][:,t];error=float(np.max(np.abs(p-old)));assert error<1e-10
        by_saved={c['outer_fold']:c for c in original['outer_choices'] if c['selection_checkpoint']==turn}
        for c in report['choices']:assert c['candidate']==by_saved[c['fold']]['selected_candidate'] and c['c']==by_saved[c['fold']]['selected_c']
        actual=_metrics(y,p,np.ones(len(y)));assert abs(actual['failure_roc_auc']-roc_auc_score(y,p))<1e-12
        flipped=1-p;assert abs(roc_auc_score(1-y,flipped)-roc_auc_score(y,p))<1e-12
        refits.append({'turn':turn,'maximum_probability_difference':error,**report,'auc_if_only_probabilities_reversed':float(roc_auc_score(y,flipped))});print(json.dumps({'independent_refit_verified':turn,'max_probability_error':error}),flush=True)
    random=np.random.default_rng(20261213);signal=np.zeros((90,8192));signal[:,:16]=(2*y[:,None]-1)*6+random.normal(0,.1,(90,16));positive=np.zeros(90);zero=np.zeros(90)
    for fold in range(4):
        a=np.flatnonzero(folds!=fold);b=np.flatnonzero(folds==fold)
        probe=LinearProbe(c_reg=1,max_iter=1000);probe.fit(ActivationDataset(signal[a],y[a],[0],pd.DataFrame()));positive[b]=probe.predict(signal[b],return_proba=True)
        zero[b]=fit(np.zeros((90,8192)),y,a,b,1)[0]
    assert roc_auc_score(y,positive)>.99
    language=np.array([r['language']=='python' for r in m['tasks']],dtype=int);language_control={'counts':dict(Counter(map(int,language)))}
    if min(Counter(language).values())>=4:
        lf=stratified(language,42);lp=np.zeros(90)
        for fold in range(4):
            a=np.flatnonzero(lf!=fold);b=np.flatnonzero(lf==fold);lp[b]=fit(x[:,2,names.index('layer32/last_token')],language,a,b,.01)[0]
        language_control.update(scores(language,lp,lf),note='Diagnostic Python-vs-other-language positive control; separate labels/folds, not failure prediction.')
    geometry=[]
    for t,turn in enumerate(m['checkpoints']):
        a=x[:,t,names.index('layer32/last_token')];center=a-a.mean(0);s=np.linalg.svd(center,compute_uv=False);energy=s*s/(s@s)
        geometry.append({'turn':turn,'distinct_vectors':len({row.tobytes() for row in a}),'variable_coordinates':int(sum(a.std(0)>0)),'centered_numerical_rank':int(np.linalg.matrix_rank(center)),'variance_fraction_first_pc':float(energy[0]),'variance_entropy_effective_rank':float(np.exp(-np.sum(energy[energy>0]*np.log(energy[energy>0]))))})
    out={'status':'complete','independent_nested_refits':refits,'synthetic_learnable_signal':scores(y,positive,folds),'zero_feature_constant_control':scores(y,zero,folds),'language_positive_control':language_control,'activation_geometry':geometry,'official_test_tasks_used':0,'gpu_started':False,'duration_seconds':time.monotonic()-started}
    (ROOT/'refit-controls.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'controls_complete':True,'positive_auc':out['synthetic_learnable_signal']['auc'],'zero_feature_auc':out['zero_feature_constant_control']['auc'],'language_auc':language_control.get('auc')}),flush=True)
