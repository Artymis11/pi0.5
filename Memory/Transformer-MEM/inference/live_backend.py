"""Localhost bridge. One MEM decision per button, one 8810 RTC stream per decision."""
from paired_session import *
import asyncio, websockets, io
from PIL import Image
from openpi_client import msgpack_numpy as mp
from time import perf_counter
def rgb(b):
    with Image.open(io.BytesIO(b)) as im:
        assert im.format=="PNG" and im.mode=="RGB" and im.size==(224,224)
        return np.asarray(im)
class Endpoint:
    def __init__(self,session):
        self.session=session
        self.last_tick=None
    def run(self,req):
        t=perf_counter()
        assert req['prompt']==GOAL
        x=np.stack([req['observation/image'],req['observation/wrist_image']])
        s=req['observation/state']
        assert s.shape==(7,) and s.dtype==np.float32 and np.isfinite(s).all()
        assert x.shape==(2,224,224,3) and x.dtype==np.uint8
        r=req['mem']
        if r['op']=='plan':
            prev=r['prior']
            assert isinstance(prev,list) and len(prev) in (0,5)
            xx=np.stack([np.stack([rgb(a),rgb(b)]) for a,b,_ in prev]+[x] if prev else [x]*6)
            ss=np.stack([np.array(z,np.float32) for _,_,z in prev]+[s] if prev else [s]*6)
            result=self.session.decide(GOAL,xx,ss,r['old'],bool(prev))
            self.last_tick=None
            result['ms']=1000*(perf_counter()-t)
            print('MEM640',r['old'],result['raw_summary'],result['summary'],'8810',COLORS[result['choice']],result['ms'],flush=True)
            return result
        if r['op']!='act':raise ValueError('request')
        tick=float(r['time'])
        if not np.isfinite(tick) or (self.last_tick is not None and tick<=self.last_tick):raise ValueError('time')
        prefix=None
        d=0
        if 'rtc' in req:
            d=req['rtc']['committed_steps'];z=req['rtc']['prefix']
            assert type(d)==int and 1<=d<=24 and z.shape==(d,32) and z.dtype==np.float32 and np.isfinite(z).all()
            prefix=np.zeros((50,32),np.float32)
            prefix[:d]=z
        y,a=self.session.act(GOAL,x,s,r['episode'],prefix,d)
        self.last_tick=tick
        assert a.dtype==np.float32 and np.isfinite(y).all()
        return dict(actions=np.asarray(y,dtype=np.float32),rtc_normalized=a,episode=r['episode'],server_timing=dict(rtc_guided=0,rtc_conditioned=int(d>0),rtc_conditioned_steps=d,infer_ms=1000*(perf_counter()-t)))
def warm(session,path):
    # Replay real held-out observations. Only the sampled intent selects the next clip.
    # The evaluator tracks ground truth separately; the planner never receives it.
    f=np.load(path/'holdout.npz')
    assert tuple(f['color'])==tuple(c for c in COLORS for _ in range(6))
    x,s=f['img'],f['state']
    old=0
    seen=set()
    log=[]
    j=0
    for i in range(25):
        seq=slice(1,None) if i else [0]*6
        t=perf_counter()
        r=session.decide(GOAL,x[j,seq],s[j,seq],old,bool(i))
        assert r['mode']=='raw-v1' and r['summary']==r['raw_summary'] and not r['recovered']
        c=r['choice']
        expected=sum(8>>k for k in seen)
        e=dict(i=i,old=old,summary=r['summary'],expected=expected,choice=COLORS[c],prob=r['prob'],
               clip=j if i else None,decision_ms=round(1000*(perf_counter()-t),1))
        print('RAW_EVAL',json.dumps(e),flush=True)
        log.append(e)
        old=r['summary']
        if i==24:break
        if i%4==0:seen.clear()
        seen.add(c)
        j=6*c+(i//4)
        a,raw=session.act(GOAL,x[j,0],s[j,0],r['episode'])
        assert a.shape==(50,7) and np.isfinite(a).all()
        prefix=np.zeros_like(raw)
        prefix[:8]=raw[6:14]
        t=perf_counter()
        y,z=session.act(GOAL,x[j,0],s[j,0],r['episode'],prefix,8)
        assert np.array_equal(z[:8],prefix[:8]) and np.isfinite(y).all()
        ms=1000*(perf_counter()-t)
        Path(os.environ['OPENPI_ACTIVITY_FILE']).touch()
    session.episode=None
    report=dict(records=log,exact=sum(int(e['summary']==e['expected']) for e in log),
        distinct=[len({r['choice'] for r in log[i:i+4]}) for i in range(0,24,4)],
        repeats=sum(a['choice']==b['choice'] for a,b in zip(log[:23],log[1:24])))
    (HERE/'offline.json').write_text(json.dumps(report,indent=2))
    print('OFFLINE', {k:w for k,w in report.items() if k!='records'},flush=True)
    return ms
async def main():
    import jax,traceback
    path=HERE/'server'
    identity=HERE/'identity_pair.json'
    meta=json.loads(identity.read_bytes())
    assert meta['planner']==sha(path/'source640.json') and meta['actions']==CK and meta['mapping']==sha(HERE/'mapping.npz')
    with open_session(path,os.environ['MEM_GPU']) as session:
        hello=dict(schema='pi05-b601rs-live-v1',checkpoint_step=640,checkpoint_sha256=sha(identity),checkpoint_run=meta['run'],
            rtc_implementation='trained',rtc_max_delay=24,norm_stats_sha256=NORM,openpi_revision='215abfb217dbac7d5f1273282331b9b1866c0479',
            stateless=False,smoke_noise_seed=None,source_hz=30,action_horizon=50,action_dim=7,state_dim=7,state_coordinates='b601rs_native_motor_deg',
            action_coordinates='b601rs_recorded_targets_deg',device_kind=jax.devices()[0].device_kind,goal=GOAL,memory_protocol='raw-history-v1',pair=meta)
        hello['rgb224_warmup_ms']=warm(session,path)
        ep=Endpoint(session)
        async def handle(ws):
            await ws.send(mp.packb(hello))
            async for q in ws:
                try:
                    result=ep.run(mp.unpackb(q))
                    await ws.send(mp.packb(result))
                    Path(os.environ['OPENPI_ACTIVITY_FILE']).touch()
                except Exception:
                    traceback.print_exc()
                    await ws.close(code=1011);return
        async with websockets.serve(handle,'localhost',int(os.environ['MEM_LOOPBACK_PORT']),compression=None,max_size=3<<20):
            print('READY',hello,flush=True)
            await asyncio.Future()
if __name__=='__main__':asyncio.run(main())
