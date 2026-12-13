"""Compare repeated 80/10/10 development splits against CV without touching official TEST."""
import json
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
from diagnostic_lib import ROOT,load,metrics,transform,fit,cv_grid

with threadpool_limits(limits=1):
    data,metadata,spec=load();y=data['y'];n=len(y);records=[]
    for seed in spec['split_sensitivity_seeds']:
        training,remaining=train_test_split(np.arange(n),test_size=18,stratify=y,random_state=seed)
        validation,evaluation=train_test_split(remaining,test_size=9,stratify=y[remaining],random_state=seed+100000)
        smaller,_=train_test_split(training,train_size=67,stratify=y[training],random_state=seed+500000)
        assert len(training)==72 and len(validation)==len(evaluation)==9
        assert not set(training)&set(remaining) and not set(validation)&set(evaluation)
        row={'seed':seed,'training_task_ids':[metadata[i]['task_id'] for i in training],
             'validation_task_ids':[metadata[i]['task_id'] for i in validation],
             'internal_evaluation_task_ids':[metadata[i]['task_id'] for i in evaluation],
             'checkpoints':{}}
        predictions={};selection={}
        for turn in (1,5,10):
            a,b=transform(data[f'X_{turn}'][training],data[f'X_{turn}'][np.r_[validation,evaluation]])
            values={}
            for c in spec['expanded_grid']:
                p,info=fit(a,y[training],b,c);values[c]=(p,info)
            if turn==5:
                for name,grid in [('old_grid',spec['original_grid']),('expanded_grid',spec['expanded_grid'])]:
                    selection[name]=min(grid,key=lambda c:metrics(y[validation],values[c][0][:9])['log_loss'])
            predictions[turn]=values
        for turn in (1,5,10):
            values=predictions[turn];primary=values[.01]
            report={'fixed_c_01':metrics(y[evaluation],primary[0][9:]),
                    'fixed_c_01_all_18_holdouts':metrics(y[np.r_[validation,evaluation]],primary[0]),
                    'training_accuracy_fixed_c_01':primary[1]['train_accuracy']}
            for name,c in selection.items():
                report[name]={'selected_c':c,**metrics(y[evaluation],values[c][0][9:])}
            a,b=transform(data[f'X_{turn}'][smaller],data[f'X_{turn}'][np.r_[validation,evaluation]])
            p,_=fit(a,y[smaller],b,.01)
            report['matched_67_training_all_18_holdouts']=metrics(y[np.r_[validation,evaluation]],p)
            fold=np.full(n,-1)
            for k,(_,v) in enumerate(StratifiedKFold(n_splits=4,shuffle=True,random_state=seed).split(np.zeros(n),y)):fold[v]=k
            cv,_=cv_grid(data[f'X_{turn}'],y,fold,[.01])
            report['four_fold_fixed_c_01']={k:v for k,v in cv[0].items() if k!='folds'}
            row['checkpoints'][str(turn)]=report
        records.append(row)
        print(json.dumps({'seed_completed':seed,'internal_evaluation_tasks':9,'official_test_tasks_used':0}),flush=True)
    summary=[]
    for turn in (1,5,10):
        for method in ['fixed_c_01','old_grid','expanded_grid','four_fold_fixed_c_01']:
            values=[row['checkpoints'][str(turn)][method] for row in records]
            summary.append({'turn':turn,'method':method,**{m:{'mean':float(np.mean([v[m] for v in values])),
                'sd_across_splits':float(np.std([v[m] for v in values],ddof=1)),
                'min':float(min(v[m] for v in values)),'max':float(max(v[m] for v in values))}
                for m in ['failure_auc','log_loss','accuracy']}})
    paired={str(turn):{'mean_auc_change_72_vs_67_same_18_evaluation_tasks':float(np.mean([
        row['checkpoints'][str(turn)]['fixed_c_01_all_18_holdouts']['failure_auc']-
        row['checkpoints'][str(turn)]['matched_67_training_all_18_holdouts']['failure_auc'] for row in records]))}
        for turn in (1,5,10)}
    report={'status':'complete','repeats':len(records),'within_train_split_counts':[72,9,9],
            'official_test_tasks_used':0,'paired_training_size_control':paired,'summary':summary,'splits':records,'epoch':time.time()}
    (ROOT/'split-comparison-results.json').write_text(json.dumps(report,indent=2)+'\n')
