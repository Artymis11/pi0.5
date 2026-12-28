from steps import *
def routines_eval(g):
    @jax.jit
    def predict(p,f,b,key):
        net=nnx.merge(g,p)
        pred=net.sample_actions(key,observe(b,False),num_steps=10)
        return (pred-b[4])[...,:7]
    @jax.jit
    def check(p,f,b):
        net=nnx.merge(g,p)
        return high_loss(net,observe(b,True),b)[1]
    @jax.jit
    def loss(p,b,key):
        return nnx.merge(g,p).compute_loss(key,observe(b,False),b[4],train=False).mean()
    return predict,check,loss
def pack(items):return tuple(np.stack(z) for z in zip(*items))
def validate(p,f,functions,val,bs,folder,step):
    start=time.monotonic()
    predict,check,loss=functions
    rng=np.random.default_rng(902)
    chunks=[];keys=[];hist=[]
    for i,(_,s,_,ts,_) in sorted(val.e.items()):
        row=next(r for r in val.rows if r['motion_episode']==i and sum(r['target_summary'])==0)
        for t in (0,max(0,ts[3]-35),len(s)-50):
            chunks.append(val.example(row,False,rng,t))
            keys.append([i,int(t)])
        candidates=[r for r in val.rows if r['feedback_clip']==i]
        for count in range(5):
            sub=[r for r in candidates if sum(r['previous'])==count]
            hist.append(val.example(sub[int(rng.integers(len(sub)))],True,rng))
    assert len(chunks)%bs==len(hist)%bs==0
    err=[];result={};losses=[]
    for j in range(0,len(chunks),bs):
        inputs=jax.device_put(pack(chunks[j:j+bs]),dp)
        diff=np.asarray(predict(p,f,inputs,jax.random.key(j+41)))
        losses.append(float(loss(p,inputs,jax.random.key(j+94))))
        err.append(((diff*scale('actions')[1]/2)**2).mean(1))
    mse=np.concatenate(err)
    assert np.isfinite(mse).all()
    result['chunk_episode_start']=keys
    result['val_rtc_loss']=float(np.mean(losses))
    result['rmse_per_chunk_axis']=np.sqrt(mse).tolist()
    result['rmse_per_episode_axis']=np.sqrt(mse.reshape(len(val.e),3,7).mean(1)).tolist()
    result['arm_deg_rmse']=float(np.sqrt(mse[:,:6].mean()))
    result['gripper_rmse']=float(np.sqrt(mse[:,6].mean()))
    print('validated action',step,result['arm_deg_rmse'],result['gripper_rmse'])
    # Exact teacher-forced argmax including EOS equals greedy sequence match.
    # Valid mass conditions on the correct summary; no filtering invalid codes.
    for mode in ['full','clear_text','last_frame']:
        metrics=[]
        for j in range(0,len(hist),bs):
            batch=list(pack(hist[j:j+bs]))
            if mode=='clear_text':batch[2]=np.zeros_like(batch[2])
            if mode=='last_frame':
                for k in [0,1]:batch[k][:,:-1]=batch[k][:,-1:]
            metrics.append(np.asarray(check(p,f,jax.device_put(tuple(batch),dp))))
        means=np.mean(metrics,0)
        assert np.isfinite(means).all()
        result[mode]=dict(zip(['memory_ce','intent_ce','valid_mass_given_summary','exact_summary'],means.tolist()))
        print('validated memory',step,mode,result[mode])
    result['seconds']=time.monotonic()-start
    (folder/'holdout.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    val=Data('val')
    for i in val.e:
        assert any(r['motion_episode']==i and sum(r['target_summary'])==0 for r in val.rows),i
        assert {sum(r['previous']) for r in val.rows if r['feedback_clip']==i}==set(range(5)),i
    print('val mapping OK')
