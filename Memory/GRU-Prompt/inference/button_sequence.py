"""One reach per RTC trial. Only visual features enter the recurrent model."""
from pathlib import Path
import time
import secrets
import numpy as np
from PIL import Image

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-50,50)))

def feature(rgb):
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
        raise ValueError("Unexpected raw front camera format")
    pic=Image.fromarray(rgb).crop((140,36,560,300)).resize((32,20), Image.Resampling.BILINEAR)
    return np.asarray(pic,np.float32).reshape(-1)/255

class ButtonSequence:
    completion_reason='button_policy_returned'
    joints=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_yaw','wrist_roll','gripper')
    # Native feedback in degrees. Bounds cover the 95 training endpoints,
    # with tracking margin. These are checks only, never motion targets.
    lower=np.array([-10,-.5,-.5,-6,-14,-9,-.5])
    upper=np.array([9,4,4,5,14,19,3])
    # Approximate reach envelopes for the fixed layout. Never used for motion.
    limits={'pink':(6,17,116,128),'gray':(-5,8,100,110),
            'yellow':(-13,4,110,125),'green':(-25,-9,103,116)}

    def __init__(self,prompts,*,repeat=False):
        self.prompts=prompts
        self.repeat=repeat
        self.last_confirmed=None
        with np.load(Path(__file__).with_name('gru.npz'),allow_pickle=False) as f:
            self.w=dict(f)
        self.colors=self.w['colors'].tolist()
        if set(self.colors)!=set(prompts):
            raise ValueError("Invalid GRU classes")
        self.active=None
        self.rounds=0

    def update(self,features):
        w=self.w
        x=np.mean(features,axis=0)-w['mean']
        x=np.maximum(0,w['enc.0.weight']@x+w['enc.0.bias'])
        x=np.tanh(w['enc.2.weight']@x+w['enc.2.bias'])
        r,z,n=np.split(w['memory.weight_ih_l0']@x+w['memory.bias_ih_l0'],3)
        a,b,c=np.split(w['memory.weight_hh_l0']@self.h+w['memory.bias_hh_l0'],3)
        n=np.tanh(n+sigmoid(r+a)*c)
        self.h=n+sigmoid(z+b)*(self.h-n)
        return sigmoid(w['predict.weight']@self.h+w['predict.bias'])

    def begin_round(self,client,stop):
        if stop.stop_requested.is_set():
            return None
        self.h=np.zeros(64,np.float32)
        self.remaining=set(self.colors)
        self.rounds+=1
        stop.event(event='memory_group_start',round_no=self.rounds,repeat=self.repeat,
                   previous=self.last_confirmed)
        return self.choose(stop)

    def choose(self,stop):
        if stop.stop_requested.is_set():
            return None
        # Only exclude the previous group's last button from this first draw.
        # It must still be pressed later in the new group.
        candidates=sorted(self.remaining-{self.last_confirmed})
        color=secrets.choice(candidates)
        stop.event(event='memory_choice',candidates=candidates,selected=color,round_no=self.rounds)
        return self.start(color,stop)

    def start(self,color,stop,*,attempt=0):
        self.attempt=attempt
        self.at_start=True
        self.still_since=None
        self.samples=[]
        self.features=None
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
        if stop.stop_requested.is_set():
            return None
        if self.attempt>=2:
            stop.event(event='button_start_paused',target=self.active)
            return None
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
        if self.features is not None:
            # Keep the same prompt, RTC episode and policy in charge for the
            # whole return. Never treat the initial withdrawal as home.
            self.observe_return(observation,stop,now)
            return
        if self.check_initial_idle(observation,now,stop):
            return
        self.samples.append((now,pan,lift,feature(observation['front'])))
        if self.peak is None or lift>self.peak[2]:
            self.peak=self.samples[-1]
        t,j1,j2,_=self.peak
        if j2>=90 and j2-lift>=12 and now-t>=.25:
            l,r,lo,hi=self.limits[self.active]
            near=[min(self.samples,key=lambda s:abs(s[0]-u)) for u in (t-.2,t,t+.2)]
            # RTC callbacks may arrive in bursts separated by >0.6s. Do not
            # bridge gaps or count the peak twice if one side is missing.
            mode='centered'
            if not all(abs(s[0]-u)<.16 for s,u in zip(near,(t-.2,t,t+.2))):
                mode='near_peak'
                window=[s for s in self.samples if abs(s[0]-t)<=.24
                        and j2-s[2]<=3 and l<=s[1]<=r and lo<=s[2]<=hi]
                near=[]
                if len(window)>=3:
                    mid=(window[0][0]+window[-1][0])/2
                    near=[window[0],min(window[1:-1],key=lambda s:abs(s[0]-mid)),window[-1]]
            ok=(l<=j1<=r and lo<=j2<=hi and len(near)==3
                and all(b[0]-a[0]>=.025 for a,b in zip(near,near[1:]))
                and len({s[3].tobytes() for s in near})==3)
            stop.event(event='memory_reach',target=self.active,pan=float(j1),lift=float(j2),confirmed=bool(ok),
                       mode=mode,offset_ms=[round((s[0]-t)*1000) for s in near])
            if ok:
                self.features=[s[3] for s in near]
            else:
                stop.request_retry('memory_reach_uncertain',expected_trial=stop.trial_id)

    def in_home_region(self,values):
        return bool(np.all((self.lower<=values)&(values<=self.upper)))

    def observe_return(self,observation,stop,now):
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

    def after_return(self,client,stop):
        started=time.perf_counter()
        scores=self.update(self.features)
        gru_ms=round((time.perf_counter()-started)*1000,3)
        available={k for k,v in zip(self.colors,scores) if v>=.8}
        done=bool(scores[-1]>=.8)
        valid=bool(np.all((scores<=.2)|(scores>=.8)) and available==self.remaining-{self.active} and done==(not available))
        stop.event(event='memory_result',target=self.active,valid=valid,gru_ms=gru_ms,
                   scores=dict(zip(self.colors+['STOP'],map(float,scores))))
        target=self.active
        self.active=None
        if not valid:
            return None
        self.last_confirmed=target
        self.remaining=available
        if stop.stop_requested.is_set():
            return None
        if done:
            stop.event(event='memory_group_complete',round_no=self.rounds,last=target)
            return self.begin_round(client,stop) if self.repeat else None
        return self.choose(stop)
