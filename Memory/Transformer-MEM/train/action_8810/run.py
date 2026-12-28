import os
import io,json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import b601rs_openpi as b
from openpi.policies import policy_config
from openpi.training import config
from verify_trained_openpi import sample_rtc_actions
here=Path.cwd()
p=Path(os.environ['MEM_ACTION_ROOT'])
ck=p/'inference_snapshots/pi05_b601rs_buttons_20261213_fullfsdp_b32/8810'
norm=(ck/'assets/local/pi05_b601rs_train/norm_stats.json').read_bytes()
assert hashlib.sha256(norm).hexdigest()=='6e452d39a42ee2c4dd8690ea6eca4b89e9e6b9e55cbfe0e9c42a06866aac3c33'
assert json.loads(norm)==json.loads((p/'input/norm_stats.json').read_bytes())
assert json.loads((ck/'snapshot.json').read_bytes())['optimizer_updates']==8810
b.select_video_backend()
b.register_config()
cfg=config.get_config(b.CONFIG_NAME)
assert cfg.model.rtc_max_delay==24
policy=policy_config.create_trained_policy(cfg,ck)
print('LOADED',flush=True)
data=np.load('inputs.npz')
meta=json.loads(Path('cases.json').read_bytes())
res={}
def run(i,n,c,label,prev=None):
    k=f'{i}_{n}_'
    obs={'observation/image':np.asarray(Image.open(io.BytesIO(data[k+'front'].tobytes()))),
         'observation/wrist_image':np.asarray(Image.open(io.BytesIO(data[k+'gripper'].tobytes()))),
         'observation/state':data[k+'s'],'prompt':meta['prompts'][c]}
    opts={}
    if prev is not None:
        prefix=np.zeros_like(prev)
        prefix[:10]=prev[12:22]
        opts=dict(prefix=prefix,delay=10)
    raw,actions=sample_rtc_actions(policy,obs,i*1000+n,**opts)
    if prev is not None:np.testing.assert_array_equal(raw[:10],prefix[:10])
    res[f'{i}_{label}']=actions
    Path(os.environ['OPENPI_ACTIVITY_FILE']).touch()
    return raw
for e in meta['episodes']:
    i,c,m=e['i'],e['c'],e['mid']
    run(i,0,c,'home')
    run(i,e['start'],c,'start')
    prev=run(i,m-30,c,'approach')
    run(i,m-18,c,'rtc',prev)
    run(i,m,c,'peak')
    run(i,e['ret'],c,'ret')
    for color in meta['prompts']:run(i,e['start'],color,'swap_'+color)
    print('episode',i,flush=True)
np.savez_compressed('outputs.npz',**res)
print('DONE',len(res),flush=True)
