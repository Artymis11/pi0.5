"""Streaming visual history baseline. Offline, no commands to a robot."""
import av
import json
import numpy as np
import torch
from gru_data import COLORS, DATASET, HERE, OUTPUT, save
from visual_memory import History, encode
import pyarrow.parquet as pq

class Session:
    def __init__(self):
        ck=torch.load(OUTPUT/'demo3_gru.pt',weights_only=True,map_location='cpu')
        assert ck['colors']==COLORS
        self.net=History()
        self.net.load_state_dict(ck['weights'])
        self.net.eval()
        self.mean=ck['mean']
        self.h=None
        self.steps=0
    @torch.inference_mode()
    def on_return(self,images):
        if len(images)!=3 or self.steps>=4: raise ValueError('Invalid reach event')
        f=torch.tensor(np.mean([encode(x) for x in images],axis=0))
        logits,self.h=self.net((f-self.mean)[None,None,:],self.h)
        self.steps+=1
        scores=logits[0,0].sigmoid()
        return {c:round(float(s),5) for c,s in zip((*COLORS,'STOP'),scores,strict=True)}

def main():
    folder=HERE/'build'/DATASET
    val=folder/'local/pi05_b601rs_val'
    entries=json.loads((folder/'conversion_manifest.json').read_bytes())['splits']['val']
    clips={c:[] for c in COLORS}
    for e in entries:
        stem="episode_%06d"%e['episode']
        state=pq.read_table(val/'data/chunk-000'/(stem+'.parquet'),columns=['observation.state'])
        peak=int(np.asarray(state['observation.state'].to_pylist())[:,1].argmax())
        with av.open(str(val/'videos/chunk-000/observation.images.front'/(stem+'.mp4'))) as stream:
            stream.streams.video[0].thread_type='AUTO'
            frames=[]
            for i,pic in enumerate(stream.decode(video=0)):
                if i in (peak-6,peak,peak+6):frames.append(pic.to_image())
                if i>=peak+6:break
        clips[e['recording']].append(frames)
    results=[]
    torch.set_num_threads(2)
    for n in range(6):
        for first,last in [('pink','yellow'),('yellow','pink')]:
            session=Session()
            prefix=[first,'green','gray']
            for c in prefix:
                scores=session.on_return(clips[c][n])
            answer=max(scores,key=scores.get)
            after=session.on_return(clips[last][n])
            results.append(dict(pair=n,history=prefix,scores=scores,predicted=answer,expected=last,after_four=after))
    save(OUTPUT/'paired_replay.json',results)
    print('last color:',sum(r['predicted']==r['expected'] for r in results),'of',len(results))
    print('stop:',sum(max(r['after_four'],key=r['after_four'].get)=='STOP' for r in results),'of',len(results))
    print(results[:2])

if __name__=='__main__':main()
