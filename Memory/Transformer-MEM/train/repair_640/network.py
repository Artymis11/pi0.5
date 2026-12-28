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
assert len(jax.devices())==1 and jax.default_backend()=='gpu'
mesh=sharding.make_mesh(1)
dp=NamedSharding(mesh,P(sharding.DATA_AXIS))
rep=NamedSharding(mesh,P())

import hashlib,ml_dtypes
from storage import layout,digest,source,old
def load(step=0):
    g,st=nnx.split(nnx.eval_shape(cfg.create,jax.random.key(51)))
    spec=flatten_dict(st.to_pure_dict())
    assert len(spec)==55 and not any("lora" in '/'.join(k) for k in spec)
    sh=sharding.fsdp_sharding(st,mesh)
    order=flatten_dict(jax.tree.unflatten(jax.tree.structure(st),list(range(55))).to_pure_dict())
    paths=flatten_dict(sh.to_pure_dict())
    out={}
    if step:
        info=json.loads((here/'snapshots'/str(step)/'index.json').read_bytes())
        assert info['step']==step and info['norm']==digest(here/'norm.json')
    for k,shape,file,sha in source['tensors']:
        k=tuple(k)
        ix=order[k]
        assert file==f'{ix:04d}.raw' and tuple(shape)==spec[k].shape and k not in out
        path=old/file
        name,dtype,dims,checksum=layout['files'][ix]
        assert name==file and dtype=='float32' and dims==shape
        if step:
            path,checksum=info['files'][ix]
        raw=Path(path).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==checksum
        x=np.frombuffer(raw,dtype=ml_dtypes.bfloat16 if step else np.float32).reshape(shape)
        assert np.isfinite(x).all()
        out[k]=jax.device_put(x.astype(np.float32,copy=False),paths[k]).block_until_ready()
        del x,raw
    assert out.keys()==spec.keys() and sum(x.size for x in out.values())==3353511696
    st.replace_by_pure_dict(unflatten_dict(out))
    print('FULL loaded',step,'base 11747, FP32 params',len(out),jax.devices(),flush=True)
    return g,st,sh

