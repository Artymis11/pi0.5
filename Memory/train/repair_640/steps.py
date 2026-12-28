from network import *
from data_mem import *
from functools import partial
from branch import Branch,contrast
B=32
STEPS=640
lr=optax.warmup_cosine_decay_schedule(5.e-7,4.e-6,40,STEPS,5.e-7)
tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(lr,b1=.9,b2=.95,weight_decay=1.e-3,mu_dtype=jnp.bfloat16))
def init_opt(p):
    osh=sharding.fsdp_sharding(jax.eval_shape(tx.init,p),mesh)
    return jax.jit(tx.init,out_shardings=osh)(p),osh
def make_step(g,high,bs,sh,osh):
    acc=B//bs
    assert B%bs==0 and bs%2==0
    def loss(p,b,key):
        net=nnx.merge(g,p)
        obs=observe(b,high is True)
        if high=="branch":return contrast(net,obs,b,key)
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
