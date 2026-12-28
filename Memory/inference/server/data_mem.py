from network import *
from task import GOAL,COLORS,summary
def tables(sp):
    def pack(s,bos):
        ids=sp.encode(s,add_bos=bos)
        assert len(ids)<=48
        return ids+[0]*(48-len(ids))
    return (jnp.asarray(pack(GOAL,True),jnp.int32),
            jnp.asarray([pack(summary(t),False) for t in itertools.product([0,1],repeat=4)],jnp.int32))
import sentencepiece as spm
import itertools
sp=spm.SentencePieceProcessor(model_file=os.environ['TOKENIZER'])
prompt,notes=tables(sp)
codes=[sp.encode(str(i)) for i in range(4)]
assert all(len(x)==1 for x in codes)
codes=jnp.array(codes).ravel()
labels=[sp.encode(summary(t),add_eos=True) for t in itertools.product([0,1],repeat=4)]
length=max(map(len,labels))
labels=jnp.array([x+[0]*(length-len(x)) for x in labels],jnp.int32)
bit=np.array([8,4,2,1],np.int32)
stats=json.loads(Path('norm.json').read_bytes())['norm_stats']
def scale(k):
    lo,hi=(np.array(stats[k][x],np.float32) for x in ('q01','q99'))
    assert np.all(hi>lo)
    return lo,hi-lo+1e-6
def norm(k,x):
    lo,r=scale(k)
    y=(x-lo)/r*2-1
    assert np.isfinite(y).all() and np.max(abs((y+1)*r/2+lo-x))<.0001
    return np.pad(y,((0,0),(0,25)))
def observe(batch,high):
    raw,s,m,y,act=batch
    x=raw.astype(jnp.float32)/255*2-1
    a,b,c=model.IMAGE_KEYS
    on=jnp.ones((x.shape[0],),bool)
    text=jnp.broadcast_to(prompt,(len(s),len(prompt)))
    return model.Observation(images={a:x[:,-1,0],b:x[:,-1,1],c:-jnp.ones_like(x[:,-1,0])},image_masks={a:on,b:on,c:~on},
        state=s[:,-1],mem_states=s[:,:-1],mem_images={a:x[:,:-1,0],b:x[:,:-1,1]},
        mem_summary=notes[m],mem_intent=None if high else jax.nn.one_hot(y,4),
        tokenized_prompt=text,tokenized_prompt_mask=text!=0)
