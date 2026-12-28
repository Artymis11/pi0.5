import sys,types,threading,time
import numpy as np
from types import SimpleNamespace as NS
import button_sequence as b
sys.modules['inference_safe_return']=NS(hold_saved_pose=lambda *a,**kw:time.sleep(.002))
def test(which,old,raw,choice):
    events=[];pose=object()
    stop=NS(stop_requested=threading.Event(),pause_requested=threading.Event(),policy_active=False,
        trial_id=5,policy_endpoint=pose,session_start_native_rad=pose,profile={},gripper_parked=False,
        event=lambda **kw:events.append(kw),retry_reason='button_policy_returned')
    stop.pause_requested.set()
    seq=b.ButtonSequence(None,repeat=True)
    seq.summary=old;seq.rounds=1;seq.start('gray',stop)
    seq.peak=(3.,0,100);seq.history=list(enumerate([None]*6))
    def fake():
        if which=='cancel':stop.stop_requested.set()
        return dict(episode='unchanged',summary=raw,raw_summary=raw,recovered=False,mode='raw-v1',choice=choice,prob=[.25]*4,ms=345)
    seq.pending_plan=(4 if which=='stale' else 5,old,tuple(range(6)),time.monotonic(),seq.background(fake))
    b._TOKEN=None
    try:task=seq.after_return(NS(robot=None),stop)
    except RuntimeError as ex:
        assert which=='stale' and 'does not match' in str(ex)
        task=None
    if which=='ok':
        assert seq.summary==raw and task==b.GOAL and seq.active==b.COLORS[choice] and b.current_token()=='unchanged'
    else:assert task is None and b._TOKEN is None and seq.summary==old
for mode in ('stale','cancel'):test(mode,9,1,1)
for old in range(16):
 for raw in range(16):
    for choice in range(4): test('ok',old,raw,choice)
print('PASS 1024 unmodified transitions, stale and cancelled handoffs rejected')

