"""FP32 master and AdamW buffers for restart. BF16 inference snapshots are self-contained."""
from network import *
import hashlib,shutil,zstandard as zstd,ml_dtypes
snap_root=Path(os.environ['MEM_SNAPSHOTS'])
shared=Path(os.environ['SHARED'])/'mem_c_1215'
resume=here/'resume'
snapplan=[1000,2000,4000,6000,8000,10000,11747]
def atomic(p,d):
    part=p.with_suffix('.partial')
    with part.open('w') as f:
        json.dump(d,f,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    part.replace(p)
def capacity():
    for path in (resume,snap_root,shared):path.mkdir(exist_ok=True)
    free=[shutil.disk_usage(x).free for x in (resume,snap_root,shared)]
    print('free bytes for master and inference',free)
    assert free[0]>35_000_000_000 and sum(free)>74_000_000_000,free
    atomic(here/'snapshot_plan.json',dict(steps=snapplan,batch=32,action_updates=8810,memory_updates=2937,seed=629))
def save_master(p,s,gen,i):
    # One rolling state on the dedicated persistent data disk, bounded temporary space.
    # Older BF16 inference snapshots and their checksums are independent of this directory.
    record=resume/'latest.json'
    if record.exists():record.replace(resume/'replacing.json')
    files=[]
    for ix,v in enumerate(jax.tree.leaves((p,s))):
        v=np.asarray(v,order='C')
        name='%04d.raw'%ix
        f=resume/name
        if f.exists() and f.stat().st_size>shutil.disk_usage(resume).free-500_000_000:
            raise OSError('No room for the largest temporary tensor')
        part=resume/(name+'.tmp')
        raw=v.view(np.uint8) if v.ndim else v.reshape(1).view(np.uint8)
        with part.open('wb') as out:
            raw.tofile(out)
            out.flush();os.fsync(out.fileno())
        part.replace(f)
        files.append([name,str(v.dtype),list(v.shape),hashlib.sha256(raw).hexdigest()])
    atomic(record,dict(files=files,step=i,rng=gen.bit_generator.state,base='pi05_base',model_leaves=len(jax.tree.leaves(p))))
    if i==1000:
        atomic(here/'snapshots/1000/rng.json',dict(rng=gen.bit_generator.state))
    print('resumable FP32 state saved',i)
def resume_at(p,s,sh,osh,gen):
    meta=json.loads((resume/'latest.json').read_bytes())
    leaves,tree=jax.tree.flatten((p,s))
    out=[]
    for a,b,(name,dtype,shape,digest) in zip(leaves,jax.tree.leaves((sh,osh)),meta['files'],strict=True):
        v=np.fromfile(resume/name,dtype=np.dtype(dtype)).reshape(shape)
        assert a.shape==v.shape and str(a.dtype)==dtype and hashlib.sha256(v.reshape(-1).view(np.uint8)).hexdigest()==digest
        out.append(jax.device_put(v,b))
    gen.bit_generator.state=meta['rng']
    return *tree.unflatten(out),meta['step']
def save_snapshot(p,i,folder):
    # Reserve the data volume for the live training state, then use remaining quota.
    name='weights_'+str(i)
    for root,minleft in [(snap_root,950_000_000),(shared,1_000_000_000),(resume,34_650_000_000)]:
        used=sum(f.stat().st_size for f in resume.glob('*.raw')) if root==resume else 0
        if shutil.disk_usage(root).free+used>=minleft+6_720_000_000:break
    else:
        # Split at tensor boundaries if no single volume has room for a whole model.
        root=None
    manifest=[]
    z=zstd.ZstdCompressor(level=1,threads=3)
    paths=[]
    for j,(k,x) in enumerate(sorted(flatten_dict(p.to_pure_dict()).items(),key=lambda kv:-kv[1].size)):
        t=np.asarray(x,dtype=ml_dtypes.bfloat16,order='C')
        buf=z.compress(t.view(np.uint8))
        dest=root
        if dest is None:
            for pool,slack in [(snap_root,850_000_000),(shared,800_000_000),(resume,35_900_000_000)]:
                own=sum(f.stat().st_size for f in resume.glob('*.raw')) if pool==resume else 0
                if shutil.disk_usage(pool).free+own>slack+len(buf):
                    dest=pool
                    break
        if dest is None:raise OSError('Insufficient quota for new snapshot')
        path=dest/name
        if path not in paths:path.mkdir();paths.append(path)
        file=path/('%03d.bf16.zst'%j)
        with file.open('xb') as h:
            h.write(buf);h.flush();os.fsync(h.fileno())
        manifest.append([k,list(t.shape),str(file),hashlib.sha256(buf).hexdigest()])
    atomic(folder/'weights.json',dict(step=i,dtype='bfloat16',tensors=manifest))
    print('saved BF16',i,paths)
def restore_snapshot(template,sh,folder):
    spec=flatten_dict(template.to_pure_dict())
    layout=flatten_dict(sh.to_pure_dict())
    data={}
    for k,shape,path,digest in json.loads((folder/'weights.json').read_bytes())['tensors']:
        k=tuple(k)
        buf=Path(path).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==digest
        t=np.frombuffer(zstd.ZstdDecompressor().decompress(buf),dtype=ml_dtypes.bfloat16).reshape(shape)
        assert t.shape==spec[k].shape
        data[k]=jax.device_put(t.astype(np.float32),layout[k])
    assert data.keys()==spec.keys()
    return jax.tree.map(lambda a,b:b,template,nnx_state(template,data))
def nnx_state(template,data):
    other=jax.tree.map(lambda a:a,template)
    other.replace_by_pure_dict(unflatten_dict(data))
    return other
