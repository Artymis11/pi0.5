import json,numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
metadata=json.loads((d/'cases.json').read_bytes())
eps=metadata['episodes']
colors=list(metadata['prompts'])
x=np.load(d/'outputs.npz')
a=np.load(d/'targets.npz')
assert len(x.files)==240 and all(x[k].shape==(50,7) and np.isfinite(x[k]).all() for k in x.files)
report={}
for phase in ['home','start','approach','rtc','peak','ret']:
    errors=[]
    for e in eps:
        i=e['i'];m=e['mid']
        n={'home':0,'start':e['start'],'approach':m-30,'rtc':m-18,'peak':m,'ret':e['ret']}[phase]
        offset=10 if phase=='rtc' else 0
        errors.append(abs(x[f'{i}_{phase}']-a[f'{i}_{n}'])[offset:])
    err=np.stack(errors).mean(1)
    report[phase]=dict(arm_mae=float(err[:,:6].mean()),mae=err.mean(0).tolist(),by_color={c:float(err[[e['c']==c for e in eps],:6].mean()) for c in colors})
    print(phase,round(report[phase]['arm_mae'],3),err.mean(0).round(2))
dist=[];gap=[]
for e in eps:
    i=e['i']
    swaps=np.stack([x[f'{i}_swap_{c}'] for c in colors])
    np.testing.assert_allclose(swaps[colors.index(e['c'])],x[f'{i}_start'],atol=1e-4)
    target=a[f"{i}_{e['start']}"]
    ds=abs(swaps-target)[:,:,:6].mean((1,2))
    dist.append(ds)
    gap.append(np.ptp(swaps[:,:,:6],axis=0).mean())
dists=np.array(dist)
ys=np.array([colors.index(e['c']) for e in eps])
matched=dists[np.arange(len(eps)),ys]
report['prompt_test']=dict(best_match=int((dists.argmin(1)==ys).sum()),matched_mae=float(matched.mean()),mismatch_mae=float((dists.sum()-matched.sum())/72),mean_range=float(np.mean(gap)),by_color={c:int((dists[ys==j].argmin(1)==j).sum()) for j,c in enumerate(colors)})
print(report['prompt_test'])
(d/'results.json').write_text(json.dumps(report,indent=2))
