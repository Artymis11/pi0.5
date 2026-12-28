"""Offline test using the four archived trials. No robot or cloud calls."""
from pathlib import Path
import json, os
import av
from button_sequence import ButtonSequence, np
from threading import Event
root=Path(os.environ['GRU_REPLAY_DIR']).resolve(strict=True)

class S:
 policy_active=True
 trial_id=1
 stop_requested=Event()
 pause_requested=Event()
 target_native_rad=None
 gripper_parked=True
 profile={'tolerance_deg':2}
 def event(self,**k):
  pass
 def request_retry(self,reason,**k):self.reason=reason;self.pause_requested.set()
s=S()
b=ButtonSequence(dict(zip(['pink','yellow','gray','green'],['pink','yellow','gray','green'])))

features={}
for f in sorted(root.rglob('observations.jsonl')):
 p=f.parent
 rows=lambda n:[json.loads(l) for l in (p/n).read_bytes().splitlines()]
 o=rows('observations.jsonl')
 seq=[r for r in rows("frame_timestamps.jsonl") if r['camera']=='front']
 s.pause_requested.clear()
 s.reason=None
 task=o[0]['task'].split()[2]
 b.start(task,s)
 assert b.active==task
 with av.open(str(p/'front.mp4')) as v:
  it=iter(v.decode(video=0))
  cur=-1
  for row in o:
   ns=row['monotonic_ns']
   idx=min(seq,key=lambda a:abs(a['capture_monotonic_ns']-ns))['frame_index']
   while cur<idx:
    img=next(it).to_ndarray(format='rgb24')
    cur+=1
   b.observe(dict(row['fields'],front=img),task=task,stop=s,timestamp=ns/1e9)
   if s.pause_requested.is_set():break
 features[task]=b.features
 # These archives stopped at the first withdrawal. No new trial is
 # permitted there in learned-return mode.
 assert b.features is not None and s.reason is None, (task,s.reason)

assert len(features)==4
s.pause_requested.clear()
orders=set()
loop=ButtonSequence(b.prompts,repeat=True)
task=loop.begin_round(None,s)
for i in range(1000):
 seq=[]
 assert loop.rounds==i+1 and not loop.h.any()
 for j in range(4):
  assert task and task not in seq
  seq.append(task)
  loop.features=features[task]
  task=loop.after_return(None,s)
 assert task!=seq[-1] and task and len(loop.remaining)==4
 orders.add(tuple(seq))
print(len(orders),'orders in 1000 groups; boundaries passed')
# Incorrect first reach, no automatic reset.
loop.features=features[next(c for c in features if c!=task)]
assert loop.after_return(None,s) is None and loop.rounds==1001
for cut in range(1,5):
 loop=ButtonSequence(b.prompts,repeat=True)
 task=loop.begin_round(None,s)
 for j in range(cut):
  loop.features=features[task]
  if j==cut-1:s.stop_requested.set()
  task=loop.after_return(None,s)
 assert task is None and loop.rounds==1
 s.stop_requested.clear()
task=b.begin_round(None,s)
for j in range(4):
 b.features=features[task]
 task=b.after_return(None,s)
assert task is None and not b.remaining
print('mismatch, stop at all four steps, single group passed')
