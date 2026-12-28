import av,hashlib,json,sys,numpy as np,pyarrow.parquet as pq
from pathlib import Path
root=Path(__file__).resolve().parent
import os
sys.path.insert(0,str(root.parent/'model'))
from image_tools import resize_with_pad
src=Path(os.environ['MEM_META'])
demos=Path(os.environ['MEM_DATA'])
m=json.loads((src/'provenance.json').read_bytes())
assert hashlib.sha256((demos/'conversion_manifest.json').read_bytes()).hexdigest()==m['manifest_sha256']
meta=json.loads((demos/'conversion_manifest.json').read_bytes())
valid={(r['recording_id'],s['source_episode']):s['saved_frames'] for r in meta['source_recordings'] for s in r['saved_recording_segments'] if s['phase']=='recording'}
fixtures=[]
for e in m['examples']:
    if e['split']!='val' :continue
    p=demos/e['video']
    t=pq.read_table(p.parents[3]/'data/chunk-000'/(p.stem+'.parquet'))
    assert len(t)==valid[tuple(e['source'])]
    s=np.asarray(t['observation.state'].to_pylist(),np.float32)
    a=np.asarray(t['action'].to_pylist(),np.float32)
    indices=[0]+e['frames']
    assert s[:,1].argmax()==indices[4]
    pics=[]
    for c in ['front','gripper']:
        with av.open(str(p).replace('images.front','images.'+c)) as f:
            imgs=[]
            for n,frame in enumerate(f.decode(video=0)):
                if n in indices:imgs.append(resize_with_pad(frame.to_ndarray(format='rgb24'),224,224))
                if n>=indices[-1]:break
        assert len(imgs)==7
        pics.append(imgs)
    fixtures.append((np.stack(pics,axis=1),s[indices],a[:50],e['color']))
img,state,action,col=map(np.stack,zip(*fixtures))
assert len(col)==24;print(col,img.shape)
np.savez_compressed(root/'server/holdout.npz',img=img,state=state,action=action,color=col)
