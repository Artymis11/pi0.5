from buttons import *
import review_raw as r
from PIL import Image,ImageDraw
import av
import numpy as np
review=json.loads((HERE/'review/review.json').read_bytes())
rows=[]
for c in COLORS:
    p=Path(review[c]['source']).resolve(strict=True)
    root=p.parents[1]
    info,eps,t=r.read_source(p,30)
    rec=root/'recordings'/json.loads((p/'state.json').read_bytes())['recording_id']
    phase=r.formal_segments(rec,eps)['saved_recording_segments']
    g=r.recorder_gaps(rec/'lerobot_record.log')
    a=np.array(t["action"].to_pylist()); s=np.array(t["observation.state"].to_pylist())
    pics=Image.new("RGB",(900,6*133))
    with av.open(str(p/info['video_path'].format(video_key=r.CAMERAS[0],chunk_index=0,file_index=0))) as stream:
        st=stream.streams.video[0]
        st.thread_type='AUTO'
        for n,e in enumerate(eps):
            lo,hi=e['dataset_from_index'],e['dataset_to_index']
            b=a[lo:hi];v=s[lo:hi];i=int(v[:,1].argmax())
            # Peak reach is an approximate event index, not evidence of switch actuation.
            stream.seek(int((lo+i)/30/st.time_base),stream=st)
            im=next(x for x in stream.decode(st) if round(x.time*30)>=lo+i)
            assert round(im.time*30)==lo+i
            pic=im.to_image().crop((146,36,506,266)).resize((180,115))
            x=180*(n%5);y=133*(n//5)
            pics.paste(pic,(x,y))
            ImageDraw.Draw(pics).text((x+2,y+115),f'{c} {n+1} f{i}',fill='white')
            da=abs(np.diff(b,axis=0));ds=abs(np.diff(v,axis=0))
            rows.append(dict(color=c,episode=n,length=len(v),peak_reach_frame=i,source_recording=rec.name,
                 loop_ms=g[n+1]['max_ms'],phase_delta_ms=phase[n]['duration_difference_ms'],
                 max_action_step=da.max(0).tolist(),max_state_step=ds.max(0).tolist(),
                 largest_action_step_frame=int(da.max(1).argmax()+1),start=v[0].tolist(),end=v[-1].tolist(),
                 reach=v[i].tolist(),pending=(c=='yellow' and n==1)))
    pics.save(HERE/(c+'_peak.jpg'),quality=90)
    print(c,flush=True)
save(HERE/'press_audit.json',rows)
