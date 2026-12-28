from data_mem import *
from openpi.models.pi0 import make_attn_mask
import hashlib
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('source640.json')=='4ff3fbd0fa375e8666e389fefbd062549b4f6f93d9ae98421d963a88ebb05e11'
assert sha('norm.json')=='6e452d39a42ee2c4dd8690ea6eca4b89e9e6b9e55cbfe0e9c42a06866aac3c33'
assert sha(os.environ['TOKENIZER'])=='8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6'
g,p=load()
print('loaded step 640',GOAL,jax.devices(),flush=True)
@jax.jit
def plan_impl(p,x,s,m):
    net=nnx.merge(g,p)
    obs=observe((x,s,m,None,None),True)
    llm=net.PaliGemma.llm
    prefix,valid,ar=net.embed_prefix(obs)
    _,kv=llm([prefix,None],positions=jnp.cumsum(valid,-1)-1,mask=make_attn_mask(valid,ar))
    mask=jnp.concatenate([jnp.broadcast_to(valid[:,None,:],(1,length,valid.shape[-1])),jnp.tril(jnp.ones((1,length,length),bool))],axis=2)
    pos=valid.sum(-1,keepdims=True)+jnp.arange(length)
    def step(i,carry):
        ids,scores=carry
        words=llm(ids[:,:length],method='embed')
        (h,_),_=llm([words,None],positions=pos,mask=mask,kv_cache=kv)
        logits=llm(h[:,i],method='decode_memory').astype(jnp.float32)
        sel=jnp.argmax(logits[0]).astype(jnp.int32)
        return ids.at[0,i+1].set(sel),scores.at[i].set(logits[0,codes])
    ids=jnp.zeros((1,length+1),jnp.int32).at[0,0].set(sp.bos_id())
    ids,scores=jax.lax.fori_loop(0,length,step,(ids,jnp.zeros((length,4),jnp.float32)))
    return ids,scores
def inputs(x,s,m):
    assert x.shape==(6,2,224,224,3) and x.dtype==np.uint8
    assert s.shape==(6,7) and np.isfinite(s).all() and 0<=m<16
    return x[None],norm('state',s)[None],np.array([m],np.int32)

def decide(x,s,m):
    ids,scores=jax.device_get(plan_impl(p,*inputs(x,s,m)))
    seq=ids[0,1:].tolist()
    at=seq.index(sp.eos_id())
    hits=[i for i,y in enumerate(np.asarray(labels)) if y[y!=0].tolist()==seq[:at+1]]
    if len(hits)!=1:raise ValueError(('Malformed raw summary',seq))
    z=scores[at].astype(float)
    if not np.all(np.isfinite(z)):raise ValueError('non-finite logits')
    pr=np.exp(z-z.max())
    return int(hits[0]),pr/pr.sum()
