from steps import *
from storage import save,steps
from pathlib import Path
def main():
    assert steps[-1]==STEPS
    train=Data('train')
    fork=Branch(train)
    gen=np.random.default_rng(12170629)
    g,p,sh=load()
    opt,osh=init_opt(p)
    work={k:make_step(g,k,bs,sh,osh) for k,bs in [(False,8),(True,8),('branch',4)]}
    print('full trainable, batch 32, micro 8 / 4 paired, fresh AdamW peak 4e-6, RTC 0..24, steps',STEPS,flush=True)
    for i in range(1,STEPS+1):
        start=time.monotonic()
        k=['branch',False,True,False][i%4]
        b=fork.batch(gen,B) if k=='branch' else train.batch(k,gen,B)
        key=jax.random.key(int(gen.integers(1<<31)))
        p,opt,metrics=work[k](p,opt,jax.device_put(b,dp),jax.device_put(key,rep))
        a=np.asarray(metrics)
        if not np.isfinite(a).all() or min(a[-2:])<=0:raise FloatingPointError(a)
        name={False:'action',True:'memory','branch':'branch'}[k]
        print(f'Step {i}: task={name} loss={a[0]:.7f} grad={a[-2]:.6f} update={a[-1]:.7f} seconds={time.monotonic()-start:.4f} aux={a[1:-2].tolist()} end={time.time():.2f}',flush=True)
        if i==4:print('PASS all three training updates',flush=True)
        if i in steps:save(p,i,gen)
    print('TRAIN DONE',time.ctime(),flush=True)
if __name__=='__main__':
    with sharding.set_mesh(mesh):main()

