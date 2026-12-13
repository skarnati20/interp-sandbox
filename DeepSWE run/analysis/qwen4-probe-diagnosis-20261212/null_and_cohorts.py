"""Check memorization capacity, batch effects, and early checkpoint coverage on TRAIN."""
import json
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from diagnostic_lib import ROOT,load,metrics,transform,fit,cv_grid

def stratified(y,seed=42):
    folds=np.full(len(y),-1)
    for fold,(_,v) in enumerate(StratifiedKFold(n_splits=4,shuffle=True,random_state=seed).split(np.zeros(len(y)),y)):folds[v]=fold
    return folds

with threadpool_limits(limits=1):
    data,metadata,spec=load();y=data['y'];x=data['X_5'];random=np.random.default_rng(20261212)
    null=[]
    for index in range(100):
        shuffled=random.permutation(y)
        result,_=cv_grid(x,shuffled,stratified(shuffled),[.01])
        null.append({'permutation':index,'auc':result[0]['failure_auc'],'mean_train_accuracy':result[0]['mean_train_accuracy']})
        if (index+1)%20==0:print(json.dumps({'label_shuffles_completed':index+1}),flush=True)
    batch=np.asarray([m['source_group'] for m in metadata]);folds=stratified(batch)
    batch_p=np.zeros((len(y),4))
    for fold in range(4):
        train=np.flatnonzero(folds!=fold);evaluation=np.flatnonzero(folds==fold)
        a,b=transform(x[train],x[evaluation]);model=LogisticRegression(C=.01,max_iter=1000).fit(a,batch[train])
        batch_p[evaluation]=model.predict_proba(b)
    old=(batch==0).astype(np.int64)
    old_control,_=cv_grid(x,old,stratified(old),[.01])
    leave_batch_out,_=cv_grid(x,y,batch,[.01])
    center=x.astype(np.float64)-x.mean(axis=0,dtype=np.float64)
    norms=np.linalg.norm(center,axis=1);cos=(center@center.T)/(norms[:,None]*norms[None,:]);np.fill_diagonal(cos,-np.inf)
    neighbor=cos.argmax(axis=1);repos=[m['repository'] for m in metadata]
    same=float(np.mean([repos[i]==repos[j] for i,j in enumerate(neighbor)]))
    random_same=sum(repos[i]==repos[j] for i in range(len(y)) for j in range(len(y)) if i!=j)/(len(y)*(len(y)-1))
    lengths=np.asarray([m['rollout_turns'] for m in metadata]);original=json.loads((ROOT/'regularization-results.json').read_text())
    observed=next(row['failure_auc'] for row in original['regularization_grid'] if row['turn']==5 and row['c']==.01)
    report={'status':'complete','fixed_original_recipe_label_shuffle_control':{
        'permutations':100,'observed_auc':observed,'mean_shuffled_auc':float(np.mean([r['auc'] for r in null])),
        'shuffled_auc_5th_95th_percentiles':np.quantile([r['auc'] for r in null],[.05,.95]).tolist(),
        'mean_shuffled_training_accuracy':float(np.mean([r['mean_train_accuracy'] for r in null])),
        'fraction_shuffled_auc_at_least_observed':float(np.mean([r['auc']>=observed for r in null])),
        'interpretation':'Memorization/null diagnostic for a fixed previously selected recipe; not a confirmatory significance test.',
        'results':null},
        'source_cohort_control':{'batch_counts':{str(b):int(np.sum(batch==b)) for b in set(batch)},
            'batch_prediction_accuracy':float(accuracy_score(batch,batch_p.argmax(axis=1))),
            'majority_batch_accuracy':float(max(np.bincount(batch))/len(y)),
            'batch_confusion_matrix':confusion_matrix(batch,batch_p.argmax(axis=1)).tolist(),
            'original10_vs_new80_auc':old_control[0]['failure_auc'],
            'original10_vs_new80_auc_note':'AUROC is invariant to flipping both classes and probabilities.',
            'leave_collection_batch_out_failure_prediction':{k:v for k,v in leave_batch_out[0].items() if k!='folds'}},
        'geometry_controls':{'same_repository_nearest_neighbor_fraction':same,'random_pair_same_repository_fraction':random_same,
            'nearest_neighbor_outcome_accuracy':float(np.mean(y[neighbor]==y))},
        'horizon':{'tasks':len(y),'at_least100_turns':int(np.sum(lengths>=100)),'median_turns':float(np.median(lengths)),
            'median_fraction_of_completed_actions_before_turn5':float(np.median(4/lengths)),
            'median_fraction_of_completed_actions_before_turn10':float(np.median(9/lengths))},
        'test_tasks_used':0,'epoch':time.time()}
    (ROOT/'null-and-cohort-results.json').write_text(json.dumps(report,indent=2)+'\n')
