from validate import *
from stateio import *
old=Path(os.environ["MEM_PRIOR_RUN"])
layout=json.loads((old/"snapshots/1000/rng.json").read_bytes())
MASTER=33535116968
import gc,csv
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import copy
writer=ThreadPoolExecutor(max_workers=1)
pending=None
def finish_save(wait=False):
    global pending
    if pending is not None and (wait or pending.done()):
        pending.result()
        pending=None
    return pending is None
def queue_save(hp,hs,gen,i,final=False):
    global pending
    assert pending is None
    rng=SimpleNamespace(bit_generator=SimpleNamespace(state=copy.deepcopy(gen.bit_generator.state)))
    assert all(isinstance(x,(np.ndarray,np.generic)) for x in jax.tree.leaves((hp,hs)))
    pending=writer.submit(save_master,hp,hs,rng,i)
    print('queued complete host state',i,time.ctime(),flush=True)
    if final:finish_save(True)
def compare():
    rows=[]
    for jsonfile in sorted(here.glob('snapshots/*/holdout.json'),key=lambda t:int(t.parent.name)):
        h=json.loads(jsonfile.read_bytes())
        rows.append([int(jsonfile.parent.name),h['val_rtc_loss'],h['arm_deg_rmse'],h['gripper_rmse'],
                    *[h[k][m] for k in ['full','clear_text','last_frame'] for m in ['exact_summary','valid_mass_given_summary']]])
    with (here/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['step','val_rtc_loss','arm_deg_rmse','j7_rmse','exact','valid_given_summary','no_text_exact','no_text_valid','last_frame_exact','last_frame_valid'])
        w.writerows(rows)
    shutil.copyfile(here/'comparison.csv',shared/'comparison.csv')

def advance_rng(train):
    gen=np.random.default_rng(629)
    for i in range(1,2001):
        indices=gen.integers(len(train.rows),size=B)
        if i%4!=2:
            for j in indices:
                if gen.random()>=.08:
                    gen.integers(len(train.e[train.rows[int(j)]['motion_episode']][1]))
        gen.integers(1<<31)
        if i==1000:assert gen.bit_generator.state==layout['rng'],'unexpected sampler change'
    atomic(here/'rng2000.json',gen.bit_generator.state)
    return gen
def report(p,tests,val,i,folder):
    validate(p,None,tests,val,4,folder,i)
    shutil.copyfile(folder/'holdout.json',shared/f'holdout_{i}.json')
    compare()
def checkpoint(p,opt,sh,gen,val,tests,i,final):
    finish_save(True)
    start=time.monotonic()
    folder=here/'snapshots'/str(i)
    folder.mkdir(parents=True)
    shutil.copyfile(here.parents[1]/'model/norm.json',folder/'norm.json')
    hp,hs=jax.device_get((p,opt))
    if not final:save_snapshot(hp,i,folder)
    queue_save(hp,hs,gen,i,final)
    del hp,hs
    gc.collect()
    if final:
        atomic(folder/'master.json',dict(path=str(resume),step=i,dtype='float32',model='pi05_base'))
        candidate=p
    else:
        candidate=restore_snapshot(p,sh,folder)
    print('Evaluating',i,'saved state seconds',time.monotonic()-start,flush=True)
    report(candidate,tests,val,i,folder)
    print('validated',i,'total seconds',time.monotonic()-start,flush=True)
def main():
    deadline=int(os.environ['DEADLINE'])
    assert deadline>time.time()
    capacity()
    train=Data('train');val=Data('val')
    gen=advance_rng(train)
    for step in (1000,2000):
        f=here/'snapshots'/str(step)
        f.mkdir(parents=True,exist_ok=True)
        for name in ['weights.json','norm.json','holdout.json']:
            shutil.copyfile(old/'snapshots'/str(step)/name,f/name)
    g,p,sh=load()
    opt,routines=build(g,p,sh,8)
    tests=routines_eval(g)
    assert sum(v.size*v.dtype.itemsize for v in jax.tree.leaves((p,opt)))==MASTER
    print('Verified BF16 2000 full batch=32 micro=8 accumulation=4 fsdp=2 RTC=24 AdamW reset, continuing schedule, new ramp=100 steps',time.ctime())
    assert digest(here/'snapshots/2000/holdout.json')=='120393e5a4b2c92a72144115fee3023d9fce8120824b8302c20ccebb1f1f8032'
    compare()
    print('HOLDOUT 2000 verified from prior run',time.ctime(),flush=True)
    n=1500
    probes=0
    for i in range(2001,STEPS+1):
        start=time.monotonic()
        high=i%4==2
        n+=int(not high)
        p,opt,a=advance(p,opt,routines,train,gen,i)
        seconds=time.monotonic()-start
        task='memory' if high else 'action'
        print(f'Step {i}: task={task} loss={a[0]:.7f} grad={a[-2]:.6f} update={a[-1]:.7f} seconds={seconds:.4f} aux={a[1:-2].tolist()} end={time.time():.2f}',flush=True)
        final=i==STEPS or deadline-time.time()<2600
        ready=finish_save()
        if i in snapplan or final:
            checkpoint(p,opt,sh,gen,val,tests,i,final)
        elif probes<2 and i>=2002+probes*2 and ready and i<3850:
            hp,hs=jax.device_get((p,opt))
            queue_save(hp,hs,gen,i)
            probes+=1
            del hp,hs
            gc.collect()
        if final:break
    finish_save(True)
    writer.shutdown()
    print('Finished',i,'action',n,'memory',i-n,'epochs',n*B/46986,'timestamp',time.ctime())
if __name__=='__main__':
    with sharding.set_mesh(mesh):main()
