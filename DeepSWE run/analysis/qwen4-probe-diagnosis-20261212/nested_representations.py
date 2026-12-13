"""Select regularization/representation on inner TRAIN folds, preserving outer task folds."""
import json
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from diagnostic_lib import ROOT,load,metrics,transform,fit,cv_grid,representation

RECIPES=['standardized','centered','pca8','pca16','block_mean',
         'delta_standardized','delta_centered','delta_pca8','delta_pca16']
with threadpool_limits(limits=1):
    data,metadata,spec=load();y=data['y'];folds=data['folds'];grid=spec['expanded_grid']
    predicted={name:{turn:np.full(len(y),np.nan) for turn in (1,5,10)} for name in [*RECIPES,'inner_selected_family']}
    choices=[]
    for fold in sorted(set(folds)):
        training=np.flatnonzero(folds!=fold);evaluation=np.flatnonzero(folds==fold)
        inner=np.full(len(training),-1)
        for k,(_,v) in enumerate(StratifiedKFold(n_splits=3,shuffle=True,random_state=1000+int(fold)).split(np.zeros(len(training)),y[training])):inner[v]=k
        candidates=[];best_by_recipe={};candidate_predictions={}
        for recipe in RECIPES:
            x,base=representation(data,5,recipe)
            results,_=cv_grid(x[training],y[training],inner,grid,base)
            best=min(results,key=lambda row:row['log_loss'])
            best_by_recipe[recipe]=best
            candidates.extend({'recipe':recipe,'c':r['c'],'inner_log_loss':r['log_loss'],'inner_auc':r['failure_auc']} for r in results)
            for turn in (1,5,10):
                x,base=representation(data,turn,recipe)
                a,b=transform(x[training],x[evaluation],base)
                p,info=fit(a,y[training],b,best['c'])
                predicted[recipe][turn][evaluation]=p
                candidate_predictions[(recipe,turn)]=(p,info)
        overall=min(candidates,key=lambda row:row['inner_log_loss'])
        for turn in (1,5,10):predicted['inner_selected_family'][turn][evaluation]=candidate_predictions[(overall['recipe'],turn)][0]
        choices.append({'outer_fold':int(fold),'training_tasks':len(training),'evaluation_tasks':len(evaluation),
                        'selected_family':overall,'best_by_recipe':{k:{'c':v['c'],'inner_log_loss':v['log_loss'],'inner_auc':v['failure_auc']} for k,v in best_by_recipe.items()},
                        'outer_training_ids':[metadata[i]['task_id'] for i in training],
                        'outer_evaluation_ids':[metadata[i]['task_id'] for i in evaluation],
                        'candidates':candidates})
        print(json.dumps({'outer_fold_completed':int(fold),'inner_selected_recipe':overall['recipe'],'c':overall['c']}),flush=True)
    scores=[]
    for recipe,turns in predicted.items():
        for turn,p in turns.items():
            assert np.isfinite(p).all()
            scores.append({'recipe':recipe,'turn':turn,**metrics(y,p),
                'mean_fold_auc':float(np.mean([metrics(y[folds==k],p[folds==k])['failure_auc'] for k in sorted(set(folds))]))})
    report={'status':'complete','outer_folds':4,'inner_folds':3,'selection_checkpoint':5,'recipes':RECIPES,
            'delta_definition':'X_at_checkpoint minus X_at_turn1, with no future information; turn1 delta is zero.',
            'block_mean_definition':'Mean of four contiguous2048-dimensional blocks; exploratory fixed linear projection.',
            'outer_choices':choices,'scores':scores,'test_tasks_used':0,'epoch':time.time()}
    (ROOT/'nested-representation-results.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(ROOT/'nested-oof-predictions.npz',**{f'{recipe}_{turn}':p for recipe,turns in predicted.items() for turn,p in turns.items()})
