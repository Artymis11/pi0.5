import os,time,json,math,sys
from pathlib import Path
import openpi.models
here=Path(__file__).resolve().parent
openpi.models.__path__.insert(0,str(here.parents[1]/'model/openpi_mem'))
import numpy as np
import flax.nnx as nnx
from flax.traverse_util import flatten_dict,unflatten_dict
import jax,jax.numpy as jnp
from mem_rtc import MemoryConfig
from openpi.models import model,siglip,gemma,pi0
import optax
import openpi.training.sharding as sharding
from jax.sharding import NamedSharding,PartitionSpec as P
for mod in (model,pi0,siglip,gemma):
    assert Path(mod.__file__).parent==here.parents[1]/'model/openpi_mem',mod
cfg=MemoryConfig(paligemma_variant='gemma_2b',action_expert_variant='gemma_300m',action_horizon=50,action_dim=32,max_token_len=48)
assert len(jax.devices())==2 and jax.default_backend()=='gpu'
mesh=sharding.make_mesh(2)
dp=NamedSharding(mesh,P(sharding.DATA_AXIS))
rep=NamedSharding(mesh,P())
def load():
    path=Path(os.environ['BASE'])/'params'
    assert path.resolve().name=='params' and path.parent.name=='pi05_base'
    print('base',path,'devices',jax.devices(),mesh,'rtc',cfg.rtc_max_delay)
    g,st=nnx.split(nnx.eval_shape(cfg.create,jax.random.key(51)))
    spec=flatten_dict(st.to_pure_dict())
    assert not any('lora' in '/'.join(k) for k in spec)
    assert all(v.dtype==jnp.float32 for v in spec.values()),set(v.dtype for v in spec.values())
    shards=sharding.fsdp_sharding(st,mesh)
    flat=flatten_dict(shards.to_pure_dict())
    ckpt=flatten_dict(model.restore_params(path,restore_type=np.ndarray,dtype=jnp.float32))
    assert not set(ckpt)-set(spec),list(set(ckpt)-set(spec))[:5]
    missing=set(spec)-set(ckpt)
    assert missing=={(key,x) for key in ['mem_state_proj','intent_proj'] for x in ['bias','kernel']},missing
    rng=np.random.default_rng(51)
    data={}
    for k,x in spec.items():
        if k in ckpt:v=ckpt.pop(k)
        else:
            scale=0 if k[-1]=='bias' else 1/math.sqrt(x.shape[0])
            v=rng.standard_normal(x.shape,dtype=np.float32)*scale
        assert x.shape==v.shape and np.isfinite(v).all(),k
        data[k]=jax.device_put(v,flat[k])
    st.replace_by_pure_dict(unflatten_dict(data))
    total=sum(x.size for x in data.values())
    split=sum(x.size for x in data.values() if not x.sharding.is_fully_replicated)
    assert total>3_000_000_000 and split>.95*total
    print('FULL trainable',total,'frozen',0,'sharded',split,'fresh',sorted(missing))
    return g,st,shards
