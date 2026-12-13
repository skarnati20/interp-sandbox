"""Fit nested TRAIN-only checkpoint probes from the published activation dataset."""
from pathlib import Path
import argparse,importlib.util,json
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent.parent

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dataset_dir',type=Path,required=True);parser.add_argument('--output_dir',type=Path,required=True);args=parser.parse_args();source=args.dataset_dir;output=args.output_dir
 assert not output.exists(),'Use a fresh output directory'
 tasks=sorted(json.loads((source/'train_tasks.json').read_text()),key=lambda t:t['task_id']);assert len(tasks)==90 and len({t['task_id'] for t in tasks})==90 and all(t['probe_split']=='train' for t in tasks)
 spec=json.loads((ROOT/'configs/deepswe/comparison.qwen4_fp8.turn15-20.json').read_text());values=[]
 for task in tasks:
  with np.load(source/f'representation-feat.shard{task["task_number"]}.npz',allow_pickle=False) as archive:
   assert archive['checkpoints'].tolist()==[1,5,10,15,20] and archive['layer_ids'].tolist()==spec['layers'] and archive['poolings'].tolist()==spec['poolings'];x=archive['X'][[2,3,4]].copy()
  assert x.shape==(3,2,4,8192) and np.isfinite(x).all();values.append(x)
 x=np.stack(values).astype(np.float64).reshape(90,3,8,8192);y=np.array([t['success'] for t in tasks],dtype=np.int64);folds=np.array([t['cv_fold'] for t in tasks],dtype=np.int64)
 saved=json.loads((source/'cv_folds.json').read_text())['folds']
 for fold in saved:
  assert {t['task_id'] for t in tasks if t['cv_fold']==fold['fold']}==set(fold['validation_task_ids'])
 path=ROOT/'analysis/qwen4-late-probe-audit-20261212/audit_lib.py';module_spec=importlib.util.spec_from_file_location('deepswe_published_audit',path);module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
 names=[f'layer{k}/{pool}' for pool in spec['poolings'] for k in spec['layers']];reports=[];probabilities=[]
 with threadpool_limits(limits=1):
  for index,turn in enumerate(spec['checkpoints']):
   p,r=module.nested(x[:,index],y,folds,spec,names);reports.append({'turn':turn,**r});probabilities.append(p)
 result={'status':'complete','tasks':len(tasks),'spec':spec,'reports':reports,'official_test_tasks_used':0,'interpretation':'Exploratory TRAIN cross-validation; no final TEST evaluation.'};output.mkdir(parents=True);(output/'report.json').write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(output/'oof.npz',p_success=np.stack(probabilities,axis=1),task_ids=np.array([t['task_id'] for t in tasks]),checkpoints=np.array(spec['checkpoints']))
 print(json.dumps({'status':'complete','tasks':len(tasks),'output':str(output),'official_test_tasks_used':0}))

if __name__=='__main__':main()
