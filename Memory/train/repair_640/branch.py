"""Training only. Paired branch updates preserve the deployed model and input contract."""
import os,json
from pathlib import Path
import numpy as np

class Branch:
    def __init__(self,train):
        self.data=train
        self.groups={}
        self.rows={}
        for row in train.rows:
            assert row['source']=='train'
            c=row['teacher_intent']
            if c in (1,3) and not (row['target_summary'][1] or row['target_summary'][3]):
                self.rows.setdefault(row['motion_episode'],[]).append(row)
        for i,t,j,u,h,d,gap in json.loads((Path(os.environ['MEM_META'])/'fork.json').read_bytes())['pairs']:
            assert i in self.rows and j in self.rows and gap>=5
            assert self.rows[i][0]['teacher_intent']==1 and self.rows[j][0]['teacher_intent']==3
            self.groups.setdefault((h,i),[]).append((i,t,j,u))
        self.keys=list(self.groups)
    def batch(self,gen,n):
        assert n%2==0
        items=[]
        for _ in range(n//2):
            group=self.groups[self.keys[gen.integers(len(self.keys))]]
            i,t,j,u=group[gen.integers(len(group))]
            for k,start in [(i,t),(j,u)]:
                rows=self.rows[k]
                item=self.data.example(rows[gen.integers(len(rows))],False,gen,start)
                assert item[2] in [0,2,8,10] and item[3] in (1,3)
                items.append(item)
        return tuple(np.stack(z) for z in zip(*items))

def objectives(xp,right,wrong,labels):
    # Signed, bounded margin in normalized J1. No labels are transplanted.
    # Inputs are residuals of estimated clean actions vs each real demonstration.
    a=right[:,35:,0].mean(-1)
    b=wrong[:,35:,0].mean(-1)
    sign=xp.where(labels==1,1.,-1.)
    gap=(a-b)*sign
    rank=xp.maximum(.15+xp.abs(a)-xp.abs(b),0.)
    direction=xp.maximum(.28-gap,0.)
    return (rank**2+direction**2).mean(),gap.mean(),xp.abs(a).mean()

def contrast(net,obs,b,key):
    import jax
    import jax.numpy as jnp
    from openpi.models import model
    from openpi.models.pi0 import make_attn_mask
    from openpi_train_rtc import action_prefix_mask,masked_suffix_loss
    aug,nkey,tkey,dkey=jax.random.split(key,4)
    # Augment once, then duplicate, including identical time, noise and prefix.
    obs=model.preprocess_observation(aug,obs,train=True)
    y=b[3]
    actions=b[4]
    n,h,_=actions.shape
    dup=lambda x:jnp.concatenate([x,x],axis=0)
    both=jax.tree.map(dup,obs)
    both=both.replace(mem_intent=jax.nn.one_hot(jnp.concatenate([y,4-y]),4))
    noise=jax.random.normal(nkey,actions.shape)
    delay=jax.random.randint(dkey,(n,),0,6)
    mask=action_prefix_mask(delay,h)
    times=jnp.where(mask,0.,jax.random.uniform(tkey,(n,1),minval=.80,maxval=1.))
    xt=actions+times[...,None]*(noise-actions)
    context,cm,ca=net.embed_prefix(both)
    suffix,sm,sa,cond=net._embed_rtc_actions(dup(xt),dup(times))
    valid=jnp.concatenate([cm,sm],axis=1)
    causal=jnp.concatenate([ca,sa])
    (_,hidden),_=net.PaliGemma.llm([context,suffix],positions=jnp.cumsum(valid,1)-1,
                 mask=make_attn_mask(valid,causal),adarms_cond=[None,cond])
    yes,no=jnp.split(net.action_out_proj(hidden).astype(jnp.float32),2)
    target=noise-actions
    flow=masked_suffix_loss(yes,target,mask).mean()
    right=(target-yes)*times[...,None]
    wrong=(target-no)*times[...,None]
    rank,gap,mae=objectives(jnp,right,wrong,y)
    # Equal treatment of six axes and gripper in a small clean-action anchor.
    anchor=(jnp.square(right[:,25:,:7])).mean()
    return flow+.025*rank+.06*anchor,jnp.stack([flow,rank,gap,mae,anchor])

