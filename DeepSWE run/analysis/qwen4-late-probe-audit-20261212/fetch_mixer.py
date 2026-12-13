"""Fetch only small final-mixer tensor ranges from the pinned public weight object."""
from pathlib import Path
import hashlib,json,struct,sys,urllib.request
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parents[2]))
from src.benchmark.deepswe.qwen4 import release
pinned=release();shard='model-00033-of-00033.safetensors';url=f"https://huggingface.co/{pinned['model']}/resolve/{pinned['revision']}/{shard}"
bytes_read=0

def fetch(start,end):
    global bytes_read
    request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','User-Agent':'deepswe-train-audit/1'})
    with urllib.request.urlopen(request,timeout=30) as r:
        expected=end-start+1
        assert r.status==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'), 'Server did not honor the bounded range'
        data=r.read(expected+1);assert len(data)==expected
    bytes_read+=len(data);assert bytes_read<12_000_000
    return data

length=struct.unpack('<Q',fetch(0,7))[0];assert length<1_000_000
header=fetch(8,7+length);index=json.loads(header);prefix='model.language_model.hyper_connection_mixer.';entries={k:v for k,v in index.items() if k.startswith(prefix)}
assert len(entries)==3
records={}
for name,entry in entries.items():
    assert entry['dtype']=='BF16'
    a,b=entry['data_offsets'];data=fetch(8+length+a,8+length+b-1)
    target=ROOT/(name.removeprefix(prefix)+'.bf16');target.write_bytes(data)
    records[name]={'file':target.name,'shape':entry['shape'],'dtype':entry['dtype'],'sha256':hashlib.sha256(data).hexdigest(),'data_offsets':[a,b],'bytes':len(data)}
manifest={'model':pinned['model'],'revision':pinned['revision'],'shard':shard,'pinned_full_shard_metadata':pinned['weights'][shard],'header_sha256':hashlib.sha256(header).hexdigest(),'downloaded_bytes':bytes_read,'tensors':records,'scope':'Only three final-mixer BF16 tensors downloaded; no model generation or GPU, no full-shard download. Tensor-range hashes recorded; the full shard was not locally hashed.','official_test_tasks_used':0}
(ROOT/'mixer-weights.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'status':'downloaded','bytes':bytes_read,'tensors':len(entries)}))
