"""Re-read only phase-verified split archives. No controller, camera or network."""
from pathlib import Path
import hashlib,json
import av, numpy as np, pyarrow.parquet as pq
from PIL import Image
HERE=Path(__file__).resolve().parent
import os
DATA=Path(os.environ['MEM_DATA'])
HERE=Path(os.environ['MEM_META'])
HERE.mkdir(parents=True,exist_ok=True)
COLORS=('pink','gray','yellow','green')
def crop(im):
    return np.asarray(im.crop((140,36,560,300)).resize((36,24),Image.Resampling.BILINEAR))
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    manifest=DATA/'conversion_manifest.json'
    meta=json.loads(manifest.read_bytes())
    assert meta['formal_recording_only'] and meta['numeric_labels_verified']
    allowed={}
    for r in meta['source_recordings']:
        assert digest(r['source_phase_log'])==r['source_phase_sha256']
        for s in r['saved_recording_segments']:
            assert s['phase']=='recording'
            allowed[r['recording_id'],s['source_episode']]=s['saved_frames']
    seen=set()
    index={'manifest_sha256':digest(manifest),'examples':[]}
    packs={}
    for split,n in [('train',95),('val',24)]:
        root=DATA/'local'/('pi05_b601rs_'+split)
        assert len(meta['splits'][split])==n
        clips=[];labels=[];neutral=[]
        for e in meta['splits'][split]:
            ident=(e['source_recording'],e['source_episode'])
            assert ident not in seen and e['source_episode'] not in meta['excluded'].get(e['source_recording'],[])
            seen.add(ident)
            stem='episode_%06d'%e['episode']
            state=np.asarray(pq.read_table(root/'data/chunk-000'/(stem+'.parquet'),columns=['observation.state'])['observation.state'].to_pylist())
            assert len(state)==allowed[ident] and np.isfinite(state).all()
            peak=int(state[:,1].argmax())
            steps=list(range(peak-90,peak+61,30))
            assert steps[0]>=0 and steps[-1]<len(state)
            path=root/'videos/chunk-000/observation.images.front'/(stem+'.mp4')
            with av.open(str(path)) as f:
                st=f.streams.video[0]
                assert st.frames==len(state) and float(st.average_rate)==30
                st.thread_count=3
                frames=[]
                for i,frame in enumerate(f.decode(video=0)):
                    if i==0:neutral.append(crop(frame.to_image()))
                    if i in steps:frames.append(crop(frame.to_image()))
                    if i==steps[-1]:break
            assert len(frames)==6
            clips.append(frames)
            labels.append(COLORS.index(e['recording']))
            index['examples'].append(dict(split=split,idx=len(clips)-1,source=ident,video=path.relative_to(DATA).as_posix(),frames=steps,color=e['recording']))
        packs[split]=np.array(clips)
        packs[split+'_y']=np.array(labels)
        packs[split+'_neutral']=np.array(neutral)
        print(split,packs[split].shape,np.bincount(labels),flush=True)
    np.savez_compressed(HERE/'clips.npz',**packs)
    (HERE/'provenance.json').write_text(json.dumps(index,indent=2),encoding='utf8')
if __name__=='__main__':main()
