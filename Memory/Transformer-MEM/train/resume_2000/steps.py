from network import *
from data_mem import *
from functools import partial
STEPS=11747
B=32
schedule=optax.warmup_cosine_decay_schedule(2e-6,5e-5,100,STEPS,5e-6)
def lr(count):
    # Continue original decay with a short restart ramp for the fresh Adam moments.
    ramp=jnp.minimum(1.,(count+5.)/105.)
    return schedule(count+2000)*ramp
tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(lr,b1=.9,b2=.95,weight_decay=1.e-3,mu_dtype=jnp.bfloat16))
def init_opt(p):
    osh=sharding.fsdp_sharding(jax.eval_shape(tx.init,p),mesh)
    return jax.jit(tx.init,out_shardings=osh)(p),osh
def make_step(g,high,bs,sh,osh):
    acc=B//bs
    assert B%bs==0 and bs%2==0
    def loss(p,b,key):
        net=nnx.merge(g,p)
        obs=observe(b,high)
        if high:return high_loss(net,obs,b)
        v=net.compute_loss(key,obs,b[4],train=True).mean()
        return v,jnp.array([v])
    @partial(jax.jit,in_shardings=(sh,osh,dp,rep),out_shardings=(sh,osh,rep),donate_argnums=(0,1))
    def step(p,s,bat,key):
        def body(carry,j):
            batch=jax.tree.map(lambda v:jax.lax.dynamic_slice_in_dim(v,j*bs,bs),bat)
            batch=sharding.activation_sharding_constraint(batch)
            (v,aux),grad=jax.value_and_grad(loss,has_aux=True)(p,batch,jax.random.fold_in(key,j))
            total=jax.tree.map(lambda a,b:a+b,carry,grad)
            return jax.lax.with_sharding_constraint(total,sh),jnp.append(v,aux)
        grad,stat=jax.lax.scan(body,jax.tree.map(jnp.zeros_like,p),jnp.arange(acc))
        grad=jax.tree.map(lambda v:v/acc,grad)
        updates,s=tx.update(grad,s,p)
        p=optax.apply_updates(p,updates)
        return p,s,jnp.append(stat.mean(0),jnp.stack([optax.global_norm(grad),optax.global_norm(updates)]))
    return step
def build(g,p,sh,bs):
    opt,osh=init_opt(p)
    return opt,{h:make_step(g,h,bs,sh,osh) for h in [False,True]}
def advance(p,opt,routines,data,gen,i):
    high=i%4==2
    batch=data.batch(high,gen,B)
    key=jax.random.key(int(gen.integers(1<<31)))
    p,opt,metrics=routines[high](p,opt,jax.device_put(batch,dp),jax.device_put(key,rep))
    arr=np.asarray(metrics)
    if not np.isfinite(arr).all() or min(arr[-2:])<=0:raise FloatingPointError(arr)
    return p,opt,arr
