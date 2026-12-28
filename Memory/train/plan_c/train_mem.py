from validate import *
from stateio import *
import gc,csv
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
def checkpoint(p,opt,sh,gen,val,tests,i,final):
    start=time.monotonic()
    folder=here/'snapshots'/str(i)
    folder.mkdir(parents=True)
    shutil.copyfile(here.parents[1]/'model/norm.json',folder/'norm.json')
    hp,hs=jax.device_get((p,opt))
    if not final:save_snapshot(hp,i,folder)
    save_master(hp,hs,gen,i)
    del hp,hs
    gc.collect()
    if final:
        atomic(folder/'master.json',dict(path=str(resume),step=i,dtype='float32',model='pi05_base'))
        candidate=p
    else:
        candidate=restore_snapshot(p,sh,folder)
    print('Evaluating',i,'saved state seconds',time.monotonic()-start,flush=True)
    validate(candidate,None,tests,val,4,folder,i)
    shutil.copyfile(folder/'holdout.json',shared/f'holdout_{i}.json')
    compare()
    print('validated',i,'total seconds',time.monotonic()-start,flush=True)
def main():
    deadline=int(os.environ['DEADLINE'])
    assert deadline>time.time()
    assert os.environ['OPENPI_WEIGHTS_ONLY_INTERIM']=='1'
    gen=np.random.default_rng(629)
    train=Data('train'); val=Data('val')
    capacity()
    shutil.copyfile('snapshot_plan.json',shared/'snapshot_plan.json')
    g,p,sh=load()
    opt,routines=build(g,p,sh,8)
    tests=routines_eval(g)
    assert sum(v.size*v.dtype.itemsize for v in jax.tree.leaves((p,opt)))<34_000_000_000
    print('C official pi05_base full batch=32 microbatch=8 accumulation=4 fsdp=2 RTC=24 peak_lr=5e-5 steps=',STEPS,'start',time.ctime())
    n=0
    for i in range(1,STEPS+1):
        start=time.monotonic()
        high=i%4==2
        n+=int(not high)
        p,opt,a=advance(p,opt,routines,train,gen,i)
        seconds=time.monotonic()-start
        task='memory' if high else 'action'
        print(f'Step {i}: task={task} loss={a[0]:.7f} grad={a[-2]:.6f} update={a[-1]:.7f} seconds={seconds:.4f} aux={a[1:-2].tolist()} end={time.time():.2f}',flush=True)
        final=i==STEPS or deadline-time.time()<1200
        if i in snapplan or final:
            checkpoint(p,opt,sh,gen,val,tests,i,final)
        if final:break
    print('Finished',i,'action',n,'memory',i-n,'epochs',n*B/46986,'timestamp',time.ctime())
if __name__=='__main__':
    with sharding.set_mesh(mesh):main()
