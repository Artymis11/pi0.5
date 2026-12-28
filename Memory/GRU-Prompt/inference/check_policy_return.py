from check_group_replay import b,s,root,av,np,json
import os
import pyarrow.parquet as pq
p=next(Path(os.environ['GRU_PINK_DIR']).rglob('front.mp4')).parent
rows=lambda n:[json.loads(l) for l in (p/n).read_bytes().splitlines()]
o=rows('observations.jsonl')
seq=[r for r in rows('frame_timestamps.jsonl') if r['camera']=='front']
s.pause_requested.clear()
s.reason=None
b.start('pink',s)
with av.open(str(p/'front.mp4')) as v:
 it=iter(v.decode(video=0))
 cur=-1
 for row in o:
  ns=row['monotonic_ns']
  idx=min(seq,key=lambda a:abs(a['capture_monotonic_ns']-ns))['frame_index']
  while cur<idx:
   img=next(it).to_ndarray(format='rgb24')
   cur+=1
  b.observe(dict(row['fields'],front=img),task='pink',stop=s,timestamp=ns/1e9)
  if s.pause_requested.is_set():break
print('pink',s.reason,b.endpoint,ns/1e9-b.peak[0])
assert s.reason==b.completion_reason
pose=dict(zip(b.joints,np.radians(b.endpoint)))
assert b.verify_endpoint(pose,2) and not b.verify_endpoint(dict(pose,shoulder_lift=1.8),2)
for split in ['train','val']:
 path=Path(os.environ['MEM_DATA'])/'local'/('pi05_b601rs_'+split)
 results={}
 for f in sorted((path/'data').rglob('*.parquet')):
  x=np.array(pq.read_table(f,columns=['observation.state'])['observation.state'].to_pylist())
  i=int(x[:,1].argmax())
  b.start('pink',s)
  b.peak=(i/30,)
  s.reason=None
  s.pause_requested.clear()
  for k in range(i+1,len(x)):
   b.observe_return(dict(zip([j+'.pos' for j in b.joints],x[k])),s,k/30)
   if s.pause_requested.is_set():break
  results[s.reason]=results.get(s.reason,0)+1
 print(split,results)
