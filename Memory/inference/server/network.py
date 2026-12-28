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
dp=jax.sharding.SingleDeviceSharding(jax.devices()[0])
def load():
    import zstandard,hashlib,ml_dtypes
    g,st=nnx.split(nnx.eval_shape(cfg.create,jax.random.key(51)))
    spec=flatten_dict(st.to_pure_dict())
    out={}
    # The training checkpoint was written with jax.tree.leaves(p). Validate
    # the actual NNX path order, including equal-shaped parameter leaves.
    indices=jax.tree.unflatten(jax.tree.structure(st),list(range(55)))
    order=flatten_dict(indices.to_pure_dict())
    assert len(order)==55
    for key,shape,path,sha in json.loads(Path('source640.json').read_bytes())['tensors']:
        key=tuple(key)
        assert path==f'{order[key]:04d}.raw', (key,order[key],path)
        data=(Path(os.environ['MEM_WEIGHTS_640'])/Path(path).name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==sha and key not in out
        x=np.frombuffer(data,dtype=ml_dtypes.bfloat16).reshape(shape)
        assert spec[key].shape==x.shape
        out[key]=jax.device_put(x.astype(np.float32))
    assert out.keys()==spec.keys() and len(out)==55
    st.replace_by_pure_dict(unflatten_dict(out))
    assert sum(x.size for x in jax.tree.leaves(st))==3353511696
    return g,st
