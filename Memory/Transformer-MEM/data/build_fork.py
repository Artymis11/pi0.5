from pathlib import Path
import numpy as np,json,hashlib,sys,collections,pyarrow.parquet as pq
import os
r=Path(os.environ['MEM_META'])
root=Path(os.environ['MEM_DATA'])
manifest=root/'conversion_manifest.json'
m=json.loads(manifest.read_bytes())
pr=json.loads((r/'provenance.json').read_bytes())
assert m['formal_recording_only'] and m['numeric_labels_verified'] and hashlib.sha256(manifest.read_bytes()).hexdigest()==pr['manifest_sha256']
valid={(a['recording_id'],b['source_episode']):b['saved_frames'] for a in m['source_recordings'] for b in a['saved_recording_segments'] if b['phase']=='recording'}
def get(e):
 v=root/e['video']
 t=pq.read_table(v.parents[3]/'data/chunk-000'/(v.stem+'.parquet'),use_threads=False)
 row=m['splits'][e['split']][e['idx']]
 assert [row['source_recording'],row['source_episode']]==e['source'] and len(t)==valid[tuple(e['source'])]
 s,a=[np.asarray(t[l].to_pylist(),np.float32) for l in ['observation.state','action']]
 assert s[:,1].argmax()==e['frames'][3]
 return v,s,a

from collections import Counter
out=r
assert all(hashlib.sha256(Path(d['source_phase_log']).read_bytes()).hexdigest()==d['source_phase_sha256'] for d in m['source_recordings'])
train={};verify={}
for e in pr['examples']:
 v,s,y=get(e)
 verify[e['split']+str(e['idx'])]=hashlib.sha256(s.tobytes()+y.tobytes()).hexdigest()
 if e['split']=='train' and e['color'] in ('gray','green'):
    train[e['idx']]=(s,y,1 if e['color']=='gray' else 3)
assert len(train)==48
pairs=[]
for h in range(2,26):
 groups={1:[],3:[]}
 for i,(s,a,c) in train.items():
    t=int(np.argmax(s[:,1]>=h))
    assert t>0 and t+50<len(a) and t+25<s[:,1].argmax()
    groups[c].append((i,t,s[t,:6],float(a[t+35:t+50,0].mean())))
 for ia,(i,t,x,goal) in enumerate(groups[1]):
    for ib,(j,u,y,other) in enumerate(groups[3]):
        # Prefer a similar pose at the same stage. Never swap motion labels.
        distance=float(np.linalg.norm((x-y)/[2,1,3,4,4,4]))
        if goal-other>=5 and distance<=3 and abs(x[0]-y[0])<3.5:
            pairs.append([i,t,j,u,h,round(distance,4),round(goal-other,4)])
assert all(k in verify for k in ['train0','val0'])
print('coverage', len(set(i for p in pairs for i in p[0:4:2])),len(pairs),Counter(x[4] for x in pairs))
assert min(x[-1] for x in pairs)>=5
assert not any(set(p[:4:2])-train.keys() for p in pairs)
(out/'fork.json').write_text(json.dumps(dict(pairs=pairs,verify=verify)))

