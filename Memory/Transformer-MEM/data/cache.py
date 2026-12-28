from pathlib import Path
import json,hashlib,os
import av,numpy as np,pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from image_tools import resize_with_pad
cache=Path(os.environ['CACHE'])
data=Path(os.environ['MEM_DATA'])
manifest=data/'conversion_manifest.json'
sources=json.loads((Path(os.environ['MEM_META'])/'provenance.json').read_bytes())
m=json.loads(manifest.read_bytes())
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==sources['manifest_sha256']
assert m['formal_recording_only'] and m['numeric_labels_verified']
valid={(r['recording_id'],s['source_episode']):s['saved_frames'] for r in m['source_recordings'] for s in r['saved_recording_segments'] if s['phase']=='recording'}
assert len(set(tuple(e['source']) for e in sources['examples']))==119
def convert(e):
    split=e['split']; idx=e['idx']
    row=m['splits'][split][idx]
    assert [row['source_recording'],row['source_episode']]==e['source']
    src=data/e['video']
    assert src.stem=='episode_%06d'%idx
    t=pq.read_table(src.parents[3]/'data/chunk-000'/(src.stem+'.parquet'),use_threads=False)
    n=len(t)
    assert n==valid[tuple(e['source'])] and e['frames'][-1]<n
    state=np.asarray(t['observation.state'].to_pylist(),np.float32)
    act=np.asarray(t['action'].to_pylist(),np.float32)
    assert state.shape==act.shape==(n,7) and np.isfinite(state).all() and np.isfinite(act).all()
    assert e['frames'][3]==int(state[:,1].argmax())
    p=cache/(split+str(idx))
    np.savez(str(p)+'.npz',state=state,actions=act)
    target=np.lib.format.open_memmap(str(p)+'.npy',mode='w+',dtype=np.uint8,shape=(n,2,224,224,3))
    for k,cam in enumerate(['front','gripper']):
        with av.open(str(src.parent.parent/('observation.images.'+cam)/src.name)) as f:
            st=f.streams.video[0]; st.thread_count=1
            assert st.frames==n and float(st.average_rate)==30
            for j,frame in enumerate(f.decode(video=0)):
                target[j,k]=resize_with_pad(frame.to_ndarray(format='rgb24'),224,224)
            assert j+1==n
    target.flush()
    return n
if __name__=='__main__':
    with ThreadPoolExecutor(9) as pool:
        sizes=[]
        for count,n in enumerate(pool.map(convert,sources['examples']),1):
            sizes.append(n)
            if count%10==0:print(count,sum(sizes),flush=True)
    assert sum(sizes)==58726 and len(sizes)==119
    (cache/'DONE').write_text(json.dumps(sizes))
    print('verified',len(sizes),sum(sizes),flush=True)
