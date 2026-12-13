"""Audit geometry, reproduce the original fit, and test stronger regularization."""
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
from diagnostic_lib import ROOT,load,metrics,transform,fit,cv_grid

with threadpool_limits(limits=1):
    data,metadata,spec=load();y=data['y'];folds=data['folds']
    frozen=json.loads((ROOT.parent/'qwen4-replay80-cv90-20261212/frozen-probe/manifest.json').read_text())
    old=next(c for c in frozen['cross_validation']['candidates'] if c['c_reg']==.01)
    results=[];geometry=[];parity=[]
    constant=np.asarray([float(np.mean(y[folds!=fold])) for fold in folds])
    for turn in (1,5,10):
        x=data[f'X_{turn}']
        original,pred=cv_grid(x,y,folds,[.01],dtype=np.float32)
        reference={p['task_id']:p['p_success'] for p in old['checkpoints'][str(turn)]['models']['activation']['out_of_fold']}
        delta=float(np.max(np.abs(pred[.01]-[reference[m['task_id']] for m in metadata])))
        assert delta<1e-9
        parity.append({'turn':turn,'max_original_prediction_difference':delta})
        standard,pred=cv_grid(x,y,folds,spec['expanded_grid'])
        for row in standard:results.append({'turn':turn,**row})
        numeric_difference=float(np.max(np.abs(pred[.01]-np.asarray([reference[m['task_id']] for m in metadata]))))
        centered=x.astype(np.float64)-x.mean(axis=0,dtype=np.float64)
        singular=np.linalg.svd(centered,compute_uv=False)
        energy=singular**2;prob=energy/energy.sum()
        similarity=np.corrcoef(centered.reshape(90,4,2048).transpose(1,0,2).reshape(4,-1))
        geometry.append({'turn':turn,'rows':90,'dimensions':8192,'independent_tasks':90,
             'nonconstant_dimensions':int(np.sum(np.std(x.astype(np.float64),axis=0)>0)),
             'centered_rank':int(np.sum(singular>singular[0]*1e-10)),
             'entropy_effective_rank':float(np.exp(-np.sum(prob[prob>0]*np.log(prob[prob>0])))),
             'first_8_pc_variance_fraction':float(energy[:8].sum()/energy.sum()),
             'first_16_pc_variance_fraction':float(energy[:16].sum()/energy.sum()),
             'float32_float64_max_prediction_difference_at_c_01':numeric_difference,
             'raw_row_norm_min':float(np.linalg.norm(x.astype(np.float64),axis=1).min()),
             'raw_row_norm_max':float(np.linalg.norm(x.astype(np.float64),axis=1).max()),
             'contiguous_block_centered_correlations':similarity.tolist()})
    report={'status':'complete','original_predictions_reproduced':parity,'intercept_only_cv':metrics(y,constant),
            'geometry':geometry,'regularization_grid':results,'test_tasks_used':0,'epoch':time.time()}
    (ROOT/'regularization-results.json').write_text(json.dumps(report,indent=2)+'\n')
    for turn in (1,5,10):
        best=min([r for r in results if r['turn']==turn],key=lambda r:r['log_loss'])
        print(json.dumps({'turn':turn,'best_c_by_development_log_loss':best['c'],'auc':best['failure_auc'],'log_loss':best['log_loss'],'mean_train_accuracy':best['mean_train_accuracy']}),flush=True)
