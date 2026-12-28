"""Two-task training interface for patched OpenPI JAX, independent of live controller."""
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import flax.nnx as nnx
from openpi.models.pi0 import make_attn_mask
from openpi_train_rtc import TrainingRTCPi0,TrainingRTCPi0Config

@dataclass(frozen=True)
class MemoryConfig(TrainingRTCPi0Config):
    mem_state_tokens: bool=True
    def create(self,rng):
        return MemoryRTC(self,rngs=nnx.Rngs(rng))

class MemoryRTC(TrainingRTCPi0):
    def memory_logits(self,obs,decoder_in):
        # obs contains a prefix (goal, previous text only) and video/state.
        # Separate autoregressive decoder tokens, never visible to prefix tokens.
        prefix,valid,ar=self.embed_prefix(obs)
        llm=self.PaliGemma.llm
        words=llm(decoder_in,method='embed')
        length=decoder_in.shape[1]
        x=jnp.concatenate([prefix,words],axis=1)
        valid=jnp.concatenate([valid,jnp.ones(decoder_in.shape,dtype=bool)],axis=1)
        ar=jnp.concatenate([ar,jnp.ones((length,),dtype=bool)])
        (h,_),_=llm([x,None],positions=jnp.cumsum(valid,-1)-1,mask=make_attn_mask(valid,ar))
        return llm(h[:,-length:],method='decode_memory').astype(jnp.float32)
    def memory_loss(self,obs,target,mask,bos=2):
        # target = tokenized "Memory: ...\nNext: ..." plus EOS, padded right
        dec=jnp.concatenate([jnp.full_like(target[:,:1],bos),target[:,:-1]],axis=1)
        logits=self.memory_logits(obs,dec)
        loss=-jnp.take_along_axis(jax.nn.log_softmax(logits,-1),target[...,None],axis=-1)[...,0]
        return jnp.sum(loss*mask)/jnp.maximum(mask.sum(),1)
    def joint_loss(self,rng,high_obs,target,mask,low_obs,actions,weight=1.):
        # Do not give the action target or the generated summary to the HL prefix.
        lang=self.memory_loss(high_obs,target,mask)
        flow=self.compute_loss(rng,low_obs,actions,train=True).mean()
        return flow+weight*lang,(flow,lang)
    def generate_update(self,obs,max_len=48,bos=2,eos=1):
        # Single example reference decoder for offline checks, no actuator calls.
        if obs.state.shape[0]!=1:raise ValueError('Use one episode at a time')
        ids=[bos]
        for _ in range(max_len):
            dec=jnp.array([ids+[0]*(max_len-len(ids))],dtype=jnp.int32)
            token=int(self.memory_logits(obs,dec)[0,len(ids)-1].argmax())
            if token==eos:return ids[1:]
            ids.append(token)
        raise ValueError('Truncated memory output; do not dispatch')

def text_pair(tokenizer,goal,old_memory,new_memory,skill,limit=96):
    # Raw SentencePiece processor from the pinned PaliGemma tokenizer.
    import numpy as np
    def pack(s,**kw):
        t=tokenizer.encode(s,**kw)
        if len(t)>limit:raise ValueError("Do not silently truncate a memory record")
        return np.array(t+[0]*(limit-len(t)),np.int32),np.arange(limit)<len(t)
    return (pack(f"Goal: {goal}\nMemory: {old_memory}\n",add_bos=True),
            pack(f"Memory: {new_memory}\nNext: {skill}",add_eos=True))
