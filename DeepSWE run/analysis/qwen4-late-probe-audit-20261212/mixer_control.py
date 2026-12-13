"""CPU postprocessing diagnostic for the final Qwen4 mixer; no full model replay."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from audit_lib import ROOT,load,nested
x,y,folds,m=load();started=time.monotonic();weights=json.loads((ROOT/'mixer-weights.json').read_text());snapshot=Path('/private/tmp/deepswe-qwen4-comparison-hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c');config=Qwen4MoeTextConfig(**json.loads((snapshot/'config.json').read_text())['text_config']);torch.set_num_threads(1)
module=Qwen4MoeTextGatedResidual(config,use_combine=False).bfloat16().eval();state={}
for name,item in weights['tensors'].items():
 import hashlib
 raw=(ROOT/item['file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==item['sha256'];state[name.split('hyper_connection_mixer.',1)[1]]=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(item['shape']).clone()
module.load_state_dict(state,strict=True);reports=[];values=[]
with threadpool_limits(limits=1),torch.inference_mode():
 for t,turn in enumerate(m['checkpoints']):
  raw=x[:,t,m['candidate_order'].index('layer39/last_token')]
  mixed=module(torch.from_numpy(raw.copy()).bfloat16()).float().numpy().astype(np.float64);assert mixed.shape==(90,2048) and np.isfinite(mixed).all();values.append(mixed)
  _,fit=nested(mixed[:,None,:],y,folds,m['spec'],['final_mixer/last_token']);reports.append({'turn':turn,**fit});print(json.dumps({'turn':turn,'final_mixer_auc':fit['scores']['auc']}),flush=True)
np.savez_compressed(ROOT/'final-mixer-features.npz',X=np.stack(values,axis=1),y=y,folds=folds)
result={'status':'complete','method':'Apply the pinned final learned hyper-connection mixer to saved layer39 last-token raw streams on CPU in BF16, then independently tune C with the original nested TRAIN folds.','dimensions':2048,'weights_downloaded_bytes':weights['downloaded_bytes'],'full_model_downloaded':False,'full_rollout_rerun':False,'gpu_started':False,'official_test_tasks_used':0,'limitations':['CPU BF16 postprocessing of stored float16 vectors; not a new live-vLLM or GPU activation-parity measurement.','Nonlinear mixing is applied only to last-token vectors, not to averages of token states.','Exploratory representation diagnostic; original probe and official TEST evaluation unchanged.'],'reports':reports,'duration_seconds':time.monotonic()-started}
(ROOT/'mixer-control.json').write_text(json.dumps(result,indent=2)+'\n')
