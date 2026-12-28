import numpy as np
import time,io,threading,msgpack
from PIL import Image
from task import GOAL,COLORS
from image_tools import resize_with_pad
from openpi_act_bridge import _pack_ndarray,_unpack_packet,JOINT_NAMES
_TOKEN=None
def current_token():
    if not _TOKEN:raise RuntimeError("No accepted MEM decision")
    return _TOKEN
def frame(obs):
    s=np.array([obs[j] for j in JOINT_NAMES],np.float32)
    x=np.stack([resize_with_pad(obs[k],224,224) for k in ('front','gripper')])
    assert np.isfinite(s).all() and x.dtype==np.uint8
    return x,s
def png(x):
    b=io.BytesIO()
    Image.fromarray(x).save(b,format='PNG',compress_level=3)
    return b.getvalue()
def pack_plan(frames,old):
    prior=[[png(x[0]),png(x[1]),s.tolist()] for x,s in frames[:-1]]
    x,s=frames[-1]
    q={'observation/state':s,'prompt':GOAL,'observation/image':x[0],'observation/wrist_image':x[1],'mem':dict(op='plan',old=old,prior=prior)}
    return msgpack.packb(q,default=_pack_ndarray,use_bin_type=True)
def plan(ws,frames,old):
    ws.send(pack_plan(frames,old))
    return _unpack_packet(ws.recv(timeout=5))
class ButtonSequence:
    completion_reason='button_policy_returned'
    joints=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_yaw','wrist_roll','gripper')
    # Native feedback in degrees. Bounds cover the 95 training endpoints,
    # with tracking margin. These are checks only, never motion targets.
    lower=np.array([-10,-.5,-.5,-6,-14,-9,-.5])
    upper=np.array([9,4,4,5,14,19,3])
    # Log-only layout comparison. No switch sensor or movement decision.
    limits={'pink':(6,17,116,128),'gray':(-5,8,100,110),
            'yellow':(-13,4,110,125),'green':(-25,-9,103,116)}

    def __init__(self,transport,*,repeat=False):
        self.transport=transport
        self.repeat=repeat
        self.prompts={c:GOAL for c in COLORS}
        self.active=None
        self.rounds=0
        self.last_confirmed=None
    def start(self,color,stop,*,attempt=0):
        self.prepared=None
        self.pending_plan=None
        self.attempt=attempt
        self.at_start=True
        self.still_since=None
        self.samples=[]
        self.history=[]
        self.returning=False
        self.near_home=None
        self.endpoint=None
        self.lowest_lift=float('inf')
        self.active=color
        self.peak=None
        stop.event(event='memory_task',color=color,round_no=self.rounds,attempt=attempt)
        return self.prompts[color]

    def check_initial_idle(self,observation,now,stop):
        # Never replan after leaving the demonstrated terminal region.
        # A separate native feedback sweep must confirm this before reuse.
        if not self.at_start:
            return False
        values=np.array([observation[j+'.pos'] for j in self.joints],dtype=float)
        if not self.in_home_region(values):
            self.at_start=False
            return False
        if (self.still_since is None or now-self.still_since[0]>.25
                or np.max(np.abs(values-self.still_since[1]))>.5):
            self.still_since=(now,values)
        if (not self.samples or now-self.samples[0][0]<5
                or now-self.still_since[0]<.09):
            return False
        self.endpoint=values
        stop.event(event='button_start_idle',target=self.active,attempt=self.attempt,
                   positions_deg=values.tolist())
        stop.request_retry('button_start_idle',expected_trial=stop.trial_id)
        return True

    def after_verified_idle(self,stop):
        # Keep the server MEM decision (including visual history). A fresh
        # trial resets the RTC timeline, never the summary or chosen intent.
        if stop.stop_requested.is_set():
            return None
        if not (stop.retry_reason=='button_start_idle' and stop.pause_requested.is_set()
                and not stop.policy_active and self.at_start and not self.returning
                and _TOKEN and self.active in COLORS
                and self.verify_endpoint(stop.policy_endpoint,stop.profile['tolerance_deg'])):
            stop.event(event='mem_idle_unverified',target=self.active)
            return None
        stop.event(event='mem_idle_retry',target=self.active,summary=self.summary,
                   round_no=self.rounds,attempt=self.attempt+1)
        return self.start(self.active,stop,attempt=self.attempt+1)

    def observe(self,observation,*,task,stop,timestamp=None):
        if not self.active or not stop.policy_active or stop.stop_requested.is_set() or stop.pause_requested.is_set():
            return
        now=time.monotonic() if timestamp is None else timestamp
        if task!=self.prompts[self.active] or (self.samples and now-self.samples[0][0]>28):
            stop.request_retry('memory_task_or_timeout',expected_trial=stop.trial_id)
            return
        pan=observation['shoulder_pan.pos']
        lift=observation['shoulder_lift.pos']
        if self.returning:
            # Keep the same prompt, RTC episode and policy in charge for the
            # whole return. Never treat the initial withdrawal as home.
            if now-self.peak[0]<2.3 and now-self.history[-1][0]>=.075:
                self.history.append((now,frame(observation)))
            self.observe_return(observation,stop,now)
            return
        if self.check_initial_idle(observation,now,stop):
            return
        if not self.history or now-self.history[-1][0]>=.075:
            self.history.append((now,frame(observation)))
        self.samples.append((now,pan,lift))
        if self.peak is None or lift>self.peak[2]:
            self.peak=self.samples[-1]
        t,j1,j2=self.peak
        if j2>=90 and j2-lift>=12 and now-t>=.25:
            l,r,lo,hi=self.limits[self.active]
            stop.event(event='memory_reach',target=self.active,pan=float(j1),lift=float(j2),
                       matches_demo=bool(l<=j1<=r and lo<=j2<=hi))
            # A withdrawal marks the clip, not a successful button press.
            # Let the policy finish, then use the six-frame MEM observation.
            self.returning=True
            self.observe_return(observation,stop,now)

    def in_home_region(self,values):
        return bool(np.all((self.lower<=values)&(values<=self.upper)))

    def clip_near_peak(self,offset=0.):
        t=self.peak[0]
        near=[min(self.history,key=lambda v:abs(v[0]-u)) for u in t+offset+np.arange(-3,3)]
        times=tuple(v[0] for v in near)
        if len(set(times))!=6 or max(abs(t+i-stamp) for i,stamp in enumerate(times,-3))>.48:
            return None
        return times,[v[1] for v in near]

    @staticmethod
    def background(fn):
        from concurrent.futures import Future
        future=Future()
        def worker():
            try:future.set_result(fn())
            except Exception as ex:future.set_exception(ex)
        threading.Thread(target=worker,daemon=True,name='mem-handoff').start()
        return future

    def prepare_clip(self,stop):
        # PNG encoding only. The server is still controlling the return.
        candidate=self.clip_near_peak()
        if candidate is None:return
        times,frames=candidate
        old=self.summary
        self.prepared=(stop.trial_id,old,times,self.background(lambda:pack_plan(frames,old)))

    def plan_during_verification(self,stop):
        # The motion sender and receiver have both stopped at this point.
        if (stop.stop_requested.is_set() or stop.policy_active or not self.returning
                or not self.history or not stop.pause_requested.is_set()
                or stop.retry_reason!=self.completion_reason or self.endpoint is None):
            return
        if self.prepared is None:self.prepare_clip(stop)
        if self.prepared is None:return
        trial,old,times,packed=self.prepared
        if trial!=stop.trial_id or self.summary!=old:return
        def ask():
            payload=packed.result(timeout=2)
            if stop.stop_requested.is_set():return None
            ws,metadata=self.transport._open()
            try:
                if metadata['goal']!=GOAL or metadata.get('memory_protocol')!='raw-history-v1':
                    raise ValueError('MEM handoff protocol mismatch')
                if stop.stop_requested.is_set():return None
                ws.send(payload)
                return _unpack_packet(ws.recv(timeout=5))
            finally:ws.close()
        self.pending_plan=(trial,old,times,time.monotonic(),self.background(ask))
        stop.event(event='mem_plan_overlap',summary=old,target=self.active)

    def observe_return(self,observation,stop,now):
        if self.prepared is None and now-self.peak[0]>=2.3 and self.history:
            self.prepare_clip(stop)
        values=np.array([observation[j+'.pos'] for j in self.joints],dtype=float)
        self.lowest_lift=min(self.lowest_lift,values[1])
        if (not np.all(np.isfinite(values)) or now-self.peak[0]>15
                or values[1]>self.lowest_lift+6):
            stop.request_retry('policy_return_uncertain',expected_trial=stop.trial_id)
            return
        if not self.in_home_region(values):
            self.near_home=None
            return
        if (self.near_home is None or now-self.near_home[0]>.25
                or np.max(np.abs(values-self.near_home[1]))>1.0):
            self.near_home=(now,values)
            return
        if now-self.near_home[0]>=.06:
            self.endpoint=values
            stop.event(event='policy_return_candidate',target=self.active,positions_deg=values.tolist(),
                       seconds_from_peak=round(now-self.peak[0],3))
            stop.request_retry(self.completion_reason,expected_trial=stop.trial_id)

    def verify_endpoint(self,pose,tolerance):
        if self.endpoint is None or pose is None:
            return False
        values=np.degrees([pose[j] for j in self.joints])
        return self.in_home_region(values) and bool(np.max(np.abs(values-self.endpoint))<=tolerance)

    def request(self,client,stop,frames,*,times=None):
        global _TOKEN
        from inference_safe_return import hold_saved_pose
        _TOKEN=None
        # The completed motion remains paused until the next trial starts.
        # Only a verified policy endpoint allows planning through this pause.
        handoff=(stop.pause_requested.is_set() and
                 stop.retry_reason==self.completion_reason and
                 stop.policy_endpoint is not None and not stop.policy_active)
        cancel=stop.stop_requested if handoff else stop.pause_requested
        if stop.stop_requested.is_set() or cancel.is_set():return None
        pose=stop.session_start_native_rad or stop.target_native_rad
        def ask():
            ws,metadata=self.transport._open()
            try:
                if metadata['goal']!=GOAL or metadata.get('memory_protocol')!='raw-history-v1':raise ValueError('task changed')
                return plan(ws,frames,self.summary)
            finally:ws.close()
        job=getattr(self,'pending_plan',None)
        self.pending_plan=None
        if job is not None:
            if not handoff or job[:3]!=(stop.trial_id,self.summary,times):
                raise RuntimeError('MEM handoff does not match this stroke')
            started,res=job[3:]
        else:
            started,res=time.monotonic(),self.background(ask)
        waiting=time.monotonic()
        while not res.done():
            if stop.stop_requested.is_set() or cancel.is_set():return None
            hold_saved_pose(client.robot,pose,.05,cancel_event=cancel,operator_saved_pose=stop.profile.get('operator_saved_pose',False),gripper_parked=stop.gripper_parked,arm_only=stop.session_start_native_rad is not None)
        if stop.stop_requested.is_set() or cancel.is_set():return None
        ans=res.result()
        if ans is None or stop.stop_requested.is_set() or cancel.is_set():return None
        elapsed=time.monotonic()
        stop.event(event='mem_handoff_time',overlap=job is not None,
                   elapsed_ms=round((elapsed-started)*1000,2),wait_ms=round((elapsed-waiting)*1000,2))
        if type(ans['choice'])!=int or ans['choice'] not in range(4):raise ValueError('unknown intent')
        color=COLORS[ans['choice']]
        # Protocol and motion handoff checks only. No task-level veto, repair, or reset.
        predicted=ans['summary']
        old=self.summary
        if (ans.get('mode')!='raw-v1' or type(predicted)!=int or not 0<=predicted<16
                or predicted!=ans['raw_summary'] or ans['recovered']):
            raise ValueError('not an unmodified MEM response')
        if self.active is not None and not handoff:
            raise RuntimeError('unverified motion handoff')
        stop.event(event='mem_decision',old=old,predicted=predicted,attempted=self.active,
                   selected=color,raw_summary=predicted,recovered=False,prob=ans['prob'],
                   decision_ms=ans['ms'],mode='raw-v1')
        if stop.stop_requested.is_set() or cancel.is_set():return None
        self.summary=predicted
        self.active=None
        _TOKEN=ans['episode']
        return self.start(color,stop)
    def begin_round(self,client,stop):
        if stop.stop_requested.is_set():return None
        self.active=None
        self.summary=0
        self.rounds+=1
        obs=client.robot.get_observation()
        x,s=frame(obs)
        if not self.in_home_region(s):
            stop.event(event='mem_start_pose_outside_demo',state=s.tolist())
            return None
        return self.request(client,stop,[(x,s)])
    def after_return(self,client,stop):
        if stop.stop_requested.is_set():return None
        candidate=self.clip_near_peak()
        if candidate is None:
            stop.event(event='mem_history_missing',target=self.active)
            return None
        times,frames=candidate
        return self.request(client,stop,frames,times=times)
