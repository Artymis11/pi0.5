"""Immutable 8810 sampler. No runtime construction of color instructions."""
from adapter import *
from identity import BUTTONS_SNAPSHOTS,checkpoint_identity
import os,time
def load():
    ck=BUTTONS_SNAPSHOTS/'8810'
    assert checkpoint_identity(ck,8810,buttons=True)==CK
    assert sha(Path(os.environ['OPENPI_DATA_HOME'])/'big_vision/paligemma_tokenizer.model')==TOK
    assert sha(HERE/'mapping.npz')==json.loads((HERE/'local.json').read_bytes())['mapping_sha']
    print('8810 checkpoint, norm and mapping verified',flush=True)
    import b601rs_openpi as b
    from openpi.policies import policy_config
    from openpi.training import config
    from openpi_train_rtc import TrainingRTCPi0
    from openpi.models.model import Observation
    import jax,jax.numpy as jnp,flax.nnx as nnx
    b.select_video_backend()
    b.register_config()
    cfg=config.get_config(b.CONFIG_NAME)
    policy=policy_config.create_trained_policy(cfg,ck)
    model=policy._model
    assert isinstance(model,TrainingRTCPi0) and model.rtc_max_delay==24
    assert (model.action_horizon,model.action_dim)==(50,32)
    assert jax.default_backend()=='gpu'
    with np.load(HERE/'mapping.npz') as f:ids=f['token_ids']
    # Read the actual scaled output of the checkpoint's own embedder.
    bank=model.PaliGemma.llm(jnp.asarray(ids[None,:],jnp.int32),method='embed')
    bridge=Bridge(HERE/'mapping.npz',np.asarray(bank[0],np.float32))
    graph,params=nnx.split(model)

    class Injected(TrainingRTCPi0):
        """Temporary view of the same parameters. Override only one prefix position."""
        def __init__(self,base,vec):
            self.base=base
            self.vec=vec
            self.PaliGemma=base.PaliGemma
            self.action_out_proj=base.action_out_proj
            self.action_dim=base.action_dim
            self.action_horizon=base.action_horizon
            self.rtc_max_delay=base.rtc_max_delay
        def embed_prefix(self,obs):
            tokens,mask,ar=self.base.embed_prefix(obs)
            pos=tokens.shape[1]-obs.tokenized_prompt.shape[1]+bridge.slot
            return tokens.at[:,pos,:].set(self.vec.astype(tokens.dtype)),mask,ar
        def embed_suffix(self,*args,**kwargs):return self.base.embed_suffix(*args,**kwargs)
        def _embed_rtc_actions(self,*args,**kwargs):return self.base._embed_rtc_actions(*args,**kwargs)

    @jax.jit
    def execute(p,obs,vec,noise,prefix,delay):
        view=Injected(nnx.merge(graph,p),vec)
        return view.sample_actions(jax.random.key(42),obs,noise=noise,action_prefix=prefix,delay=delay)

    class Frozen:
        def __init__(self):
            self.policy=policy
            self.bridge=bridge
        def prepare(self,x,s):
            assert x.shape==(2,224,224,3) and x.dtype==np.uint8
            assert s.shape==(7,) and s.dtype==np.float32 and np.isfinite(s).all()
            req={'observation/image':x[0],'observation/wrist_image':x[1],'observation/state':s,'prompt':FIXED}
            frame=policy._input_transform(req)
            assert int(frame['tokenized_prompt'][bridge.slot])==bridge.neutral_id
            return Observation.from_dict(jax.tree.map(lambda v:jnp.asarray(v)[None],frame))
        def sample(self,x,s,choice,noise,prefix=None,delay=0):
            if not 0<=delay<=24 or (prefix is None)!=(delay==0):raise ValueError('RTC')
            if prefix is not None:
                assert prefix.shape==(50,32) and np.isfinite(prefix).all() and prefix.dtype==np.float32
            assert noise.shape==(50,32) and np.isfinite(noise).all()
            obs=self.prepare(x,s)
            raw=np.asarray(execute(params,obs,jnp.asarray(bridge(choice)),jnp.asarray(noise[None]),
                jnp.asarray(prefix[None]) if delay else None,jnp.int32(delay) if delay else None)[0])
            if delay:np.testing.assert_array_equal(raw[:delay],prefix[:delay])
            result=policy._output_transform(dict(state=np.asarray(obs.state[0]),actions=raw.copy()))['actions']
            assert result.shape==(50,7) and np.isfinite(result).all() and np.isfinite(raw).all()
            return np.asarray(result),raw
    print('8810 frozen; loaded teacher basis',bank.shape,flush=True)
    return Frozen()

