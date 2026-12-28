"""Offline Demo 3 experiment. Uses per-reach RGB images and synthetic ordering only."""
import itertools
import json
from pathlib import Path
import random
from gru_data import COLORS, HERE, OUTPUT, save
import av
import numpy as np
import torch
from torch import nn
from PIL import Image

def encode(rgb):
    return np.asarray(rgb.crop((140,36,560,300)).resize((32,20),Image.Resampling.BILINEAR),np.float32).reshape(-1)/255

class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(1920,48),nn.ReLU(),nn.Linear(48,16),nn.Tanh())
        self.memory=nn.GRU(16,64,batch_first=True)
        self.predict=nn.Linear(64,5)
    def forward(self,x,h=None):
        y,h=self.memory(self.enc(x),h)
        return self.predict(y),h

def extract():
    groups=[[] for c in COLORS]
    held=[[] for c in COLORS]
    rows=json.loads((HERE/'review/events.json').read_bytes())
    report=json.loads((HERE/'review/review.json').read_bytes())
    if len(rows) != 120 or len({(r["color"], r["episode"]) for r in rows}) != 120:
        raise ValueError("Expected 120 distinct reviewed events")
    for k,c in enumerate(COLORS):
        p=Path(report[c]["source"])
        info=json.loads((p/'meta/info.json').read_bytes())
        path=p/info['video_path'].format(video_key='observation.images.front',chunk_index=0,file_index=0)
        episodes=[e for e in rows if e['color']==c]
        if [e["episode"] for e in episodes] != list(range(30)):
            raise ValueError(f"Unexpected episode order for {c}")
        phase = report[c]["phase_verification"]
        phases = {s["source_episode"]: s for s in phase["saved_recording_segments"]}
        if any(e["recording_id"] != phase["recording_id"] for e in episodes):
            raise ValueError("Review and event source disagree")
        for e in episodes:
            seg = phases[e["episode"]]
            if seg["phase"] != "recording" or seg["saved_frames"] != report[c]["episodes"][e["episode"]]["length"]:
                raise ValueError("Use formal recording segments only")
            if e["quality_ok"] and not 6 <= e["peak_reach_frame"] < seg["saved_frames"] - 6:
                raise ValueError("Three-frame window leaves the episode")
        val=random.Random("buttons-20261213-"+c).sample([e['episode'] for e in episodes if e['quality_ok']],6)
        with av.open(str(path)) as stream:
            st=stream.streams.video[0]
            st.thread_type='AUTO'
            start=0
            for e in episodes:
                i=e['episode']
                f=start+e['peak_reach_frame']
                start+=report[c]['episodes'][i]['length']
                if not e['quality_ok']:continue
                stream.seek(int((f-6)/30/st.time_base),stream=st)
                pics=[]
                for frame in stream.decode(st):
                    t=round(frame.time*30)
                    if t in (f-6,f,f+6):pics.append(encode(frame.to_image()))
                    if t>=f+6:break
                assert len(pics)==3
                (held if i in val else groups)[k].append(np.mean(pics,axis=0))
    return [[torch.tensor(np.stack(g)) for g in split] for split in (groups,held)]

def sequences(groups,n,gen):
    order=torch.tensor(list(itertools.permutations(range(4)))).repeat(n,1)
    data=torch.stack([g[torch.randint(len(g),(len(order),),generator=gen)] for g in groups],1)
    x=data[torch.arange(len(order))[:,None],order]
    y=1-nn.functional.one_hot(order,4).cumsum(1)
    return x,torch.cat((y,(y.sum(-1)==0).unsqueeze(-1)),2).float()

def train():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    groups,held=extract()
    mean=torch.cat(groups).mean(0)
    model=History()
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.003)
    gen=torch.Generator().manual_seed(123)
    for i in range(500):
        x,y=sequences(groups,4,gen)
        logits,_=model(x-mean)
        loss=nn.functional.binary_cross_entropy_with_logits(logits,y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(weights=model.state_dict(),mean=mean,colors=COLORS),OUTPUT/'demo3_gru.pt')
    with torch.no_grad():
        results={}
        preds=[]
        for n in range(6):
            x,y=sequences([g[n:n+1] for g in held],1,gen)
            logits,_=model(x-mean)
            reset,_=model(x[:,2:3]-mean)
            pred=logits.argmax(-1)
            preds.append(torch.stack((pred[:,2]==y[:,2].argmax(-1), reset[:,0].argmax(-1)==y[:,2].argmax(-1),
                pred[:,3]==4,((logits>0)==y.bool()).all(2).all(1)),1))
        counts=torch.cat(preds).sum(0).tolist()
        results=dict(criterion="reach, not switch",training_episodes=sum(map(len,groups)),heldout_episodes=sum(map(len,held)),
            synthetic_orders=144,correct_last=counts[0],correct_last_with_only_most_recent=counts[1],
            stop_at_four=counts[2],all_step_masks_correct=counts[3],training_loss=float(loss.detach()))
        print(results)
        save(OUTPUT/'memory_result.json',results)

if __name__=="__main__":train()
