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
cache=Path(os.environ['CACHE'])
assert (cache/'DONE').is_file()
stats=json.loads((Path(__file__).resolve().parents[1]/'model/norm.json').read_bytes())['norm_stats']
def scale(k):
    lo,hi=(np.array(stats[k][x],np.float32) for x in ('q01','q99'))
    assert np.all(hi>lo)
    return lo,hi-lo+1e-6
def norm(k,x):
    lo,r=scale(k)
    y=(x-lo)/r*2-1
    assert np.isfinite(y).all() and np.max(abs((y+1)*r/2+lo-x))<.0001
    return np.pad(y,((0,0),(0,25)))
class Data:
    def __init__(self,split):
        self.rows=[json.loads(l) for l in (Path(os.environ['MEM_META'])/(split+'_fixed.jsonl')).read_text().splitlines()]
        # The first feedback of the NEXT group must also be trained from 1111.
        # It has the same label as the first feedback from 0000.
        self.rows.extend([dict(r,previous=[1]*4) for r in self.rows
                          if r['feedback_clip'] is not None and sum(r['previous'])==0])
        self.e={}
        for r in json.loads((Path(os.environ['MEM_META'])/'provenance.json').read_bytes())['examples']:
            if r['split']!=split:continue
            k=r['idx']
            path=str(cache/(split+str(k)))
            with np.load(path+'.npz') as z:
                self.e[k]=(np.load(path+'.npy',mmap_mode='r'),norm('state',z['state']),norm('actions',z['actions']),r['frames'],r['color'])
        for r in self.rows:
            assert r['source']==split and r['goal']==GOAL
            assert self.e[r['motion_episode']][-1]==COLORS[r['teacher_intent']]
            assert abs(sum(r['teacher_distribution'])-1)<1e-6 and r['teacher_distribution'][r['teacher_intent']]>0
        print('verified',split,len(self.rows),len(self.e),'prompt',GOAL,'label length',length)
    def example(self,r,high,gen,t=None):
        i=r['feedback_clip'] if high else r['motion_episode']
        img,s,a,frames,_=self.e[0 if i is None else i]
        if high:
            indices=[0]*6 if i is None else frames
            return img[indices],s[indices],r['previous']@bit,r['target_summary']@bit,np.array(r['teacher_distribution'],np.float32)
        if t is None:
            t=0 if gen.random()<.08 else gen.integers(len(a))
        indices=np.maximum(0,t-np.arange(5,-1,-1)*30)
        return img[indices],s[indices],r['target_summary']@bit,np.int32(r['teacher_intent']),a[np.minimum(t+np.arange(50),len(a)-1)]
    def batch(self,high,gen,n):
        return tuple(np.stack(z) for z in zip(*(self.example(self.rows[i],high,gen) for i in gen.integers(len(self.rows),size=n))))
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
def high_loss(net,obs,batch):
    # At the final summary token, predict the latent intent over four single-token codes.
    target=labels[batch[3]]
    dec=jnp.concatenate([jnp.full_like(target[:,:1],sp.bos_id()),target[:,:-1]],axis=1)
    logits=net.memory_logits(obs,dec)
    mask=target!=0
    last=mask.sum(1)-1
    language=optax.softmax_cross_entropy_with_integer_labels(logits,target)
    ce=(language*mask).sum()/mask.sum()
    scores=logits[jnp.arange(len(dec)),last][:,codes]
    dist=batch[4]
    policy=optax.softmax_cross_entropy(scores,dist).mean()
    valid=(jax.nn.softmax(scores)*(dist>0)).sum(1).mean()
    correct=jnp.all((logits.argmax(-1)==target)|~mask,1).mean()
    return ce+policy,jnp.stack([ce,policy,valid,correct])
