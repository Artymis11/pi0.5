from pathlib import Path
import os,hashlib,json,shutil,math
here=Path(__file__).resolve().parent
old=Path(os.environ['MEM_MASTER_11747'])
def digest(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def publish(path,obj):
    temp=path.with_suffix('.part')
    with temp.open('x') as f:
        json.dump(obj,f,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    temp.replace(path)
layout=json.loads((here/'master_11747.json').read_bytes())
source=json.loads((here/'source11747.json').read_bytes())
assert digest(here/'source11747.json')=='cdda9a9c4bfb96b5c0524c2195c837e9777076dc1b2eb248182393736cba99a0'
assert source['source']==digest(here/'master_11747.json') and layout['step']==11747
assert digest(here.parents[1]/'model/norm.json')=='6e452d39a42ee2c4dd8690ea6eca4b89e9e6b9e55cbfe0e9c42a06866aac3c33'
steps=(320,640)
def reserve():
    assert json.loads((old/'latest.json').read_bytes())==layout
    roots=[Path(os.environ['MEM_REPAIR_SLOTS']),here/'slots']
    for root in roots:
        assert root.resolve()==root
        root.mkdir()
    room=lambda root:shutil.disk_usage(root).free-(2<<30)
    slots={str(s):[None]*55 for s in steps}
    sizes=[2*math.prod(a[2]) for a in layout['files'][:55]]
    assert sum(sizes)==6707023392
    for n,i,s in sorted([(n,i,s) for s in steps for i,n in enumerate(sizes)],reverse=True):
        root=max(roots,key=room)
        assert room(root)>n
        path=root/f'{s}_{i:04d}.raw'
        with path.open('xb') as f:
            os.posix_fallocate(f.fileno(),0,n)
            os.fsync(f.fileno())
        assert path.stat().st_size==n and path.stat().st_blocks*512>=n
        slots[str(s)][i]=str(path)
    publish(here/'slots.json',slots)
    publish(here/'snapshot_plan.json',dict(base=11747,steps=steps,model='full',dtype='bfloat16',bytes=2*sum(sizes)))
    print('reserved bytes',2*sum(sizes),'remaining',[shutil.disk_usage(r).free for r in roots])
def save(p,step,rng):
    import jax,numpy as np,ml_dtypes
    folder=here/'snapshots'/str(step)
    folder.mkdir(parents=True)
    files=[]
    for path,a in zip(json.loads((here/'slots.json').read_bytes())[str(step)],jax.tree.leaves(p),strict=True):
        path=Path(path)
        assert path.resolve()==path and path.stat().st_size==2*a.size
        x=np.asarray(a,dtype=ml_dtypes.bfloat16,order='C')
        assert np.isfinite(x).all()
        check=hashlib.sha256(x.view(np.uint8)).hexdigest()
        with path.open('r+b') as f:
            x.tofile(f)
            f.flush();os.fsync(f.fileno())
        assert digest(path)==check
        files.append((str(path),check))
        del x
    shutil.copyfile(here.parents[1]/'model/norm.json',folder/'norm.json')
    assert digest(folder/'norm.json')==digest('norm.json') and len(files)==55
    publish(folder/'index.json',dict(step=step,base=11747,files=files,norm=digest('norm.json'),rng=rng.bit_generator.state))
    print('SAVE VERIFIED',step,flush=True)
if __name__=='__main__':reserve()

