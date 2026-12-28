import sys
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'data'))
import os
from buttons import *
sys.path.insert(0,str(LEGACY/'openpi_sources'))
import numpy as np, pyarrow.parquet as pq, av
from image_tools import resize_with_pad
from PIL import Image
import io
dataset=Path(os.environ['MEM_DATA'])
val=dataset/'local/pi05_b601rs_val'
entries=json.loads((dataset/'conversion_manifest.json').read_bytes())['splits']['val']
pack={}; targets={}; meta=[]
for e in entries:
    i=e['episode']
    stem=f'episode_{i:06d}'
    t=pq.read_table(val/'data/chunk-000'/(stem+'.parquet'))
    a=np.array(t['action'].to_pylist(),np.float32)
    s=np.array(t['observation.state'].to_pylist(),np.float32)
    mid=int(s[:,1].argmax())
    start=int(np.argmax(s[:,1]>10))
    frames=sorted(set([0,start,mid-30,mid-18,mid,min(mid+45,len(t)-52)]))
    for c in ['front','gripper']:
        with av.open(str(val/f'videos/chunk-000/observation.images.{c}'/(stem+'.mp4'))) as v:
            v.streams.video[0].thread_type='AUTO'
            for n,fr in enumerate(v.decode(video=0)):
                if n in frames:
                    im=resize_with_pad(fr.to_ndarray(format='rgb24'),224,224)
                    b=io.BytesIO()
                    Image.fromarray(im).save(b,format='PNG',compress_level=3)
                    pack[f'{i}_{n}_{c}']=np.frombuffer(b.getvalue(),dtype=np.uint8)
                if n>=frames[-1]:break
    for n in frames:
        pack[f'{i}_{n}_s']=s[n]
        targets[f'{i}_{n}']=a[n:n+50]
    meta.append(dict(i=i,c=e['recording'],mid=mid,start=start,ret=frames[-1]))
save(out/'cases.json',dict(prompts=PROMPTS,episodes=meta))
np.savez(out/'inputs.npz',**pack)
np.savez(out/'targets.npz',**targets)
print(len(meta),len(pack))
