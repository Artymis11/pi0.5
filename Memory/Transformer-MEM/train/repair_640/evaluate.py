from validate import *
from storage import publish,steps
import gc
marker=Path(os.environ['OPENPI_ACTIVITY_FILE'])
def branch_eval(g,p,val,folder):
    @jax.jit
    def run(p,b,noise,d):
        net=nnx.merge(g,p)
        return net.sample_actions(jax.random.key(51),observe(b,False),num_steps=10,
            noise=noise,action_prefix=b[4],delay=d)[...,:7]
    def predict(examples,delays,seed):
        # Shared observation/noise. The only intervention is the intent.
        cols=np.array([1,3,1,3],np.int32)
        b=list(pack([examples[0],examples[0],examples[1],examples[1]]))
        b[3]=cols
        noise=jax.random.normal(jax.random.key(seed),(1,50,32))
        pred=np.asarray(run(p,jax.device_put(tuple(b),dp),jnp.tile(noise,(4,1,1)),jnp.array(delays)))
        assert np.isfinite(pred).all()
        lo,span=scale('actions')
        out=(pred+1)*span/2+lo
        for j,d in enumerate(delays):
            if d:assert np.max(abs(pred[j,:d]-b[4][j,:d,:7]))<1.e-5
        marker.touch()
        return out.reshape(2,2,50,7)
    rows=[]
    for i,(_,s,_,ts,color) in sorted(val.e.items()):
        if color not in ('gray','green'):continue
        row=next(r for r in val.rows if r['motion_episode']==i and sum(r['target_summary'])==0)
        q=(s[:,1]+1)*scale('state')[1][1]/2+scale('state')[0][1]
        for h in (5,20,50):
            t=int(np.argmax(q>=h))
            raw,states,m,c,y=val.example(row,False,None,t)
            item=(raw,states,np.int32(10),c,y)
            lo,span=scale('actions')
            target=(y[:,:7]+1)*span/2+lo
            for seed in (42,83,105):
                pred=predict([item,item],[0,0,8,8],seed)
                for d,est in zip([0,8],pred):
                    err=est[int(c==3),d:]-target[d:]
                    rows.append(dict(idx=i,h=h,delay=d,seed=seed,color=color,gray=float(est[0,-1,0]),
                      green=float(est[1,-1,0]),label=float(target[-1,0]),rmse=np.sqrt((err**2).mean(0)).tolist()))
    assert len(rows)==216
    stats={}
    for h in (5,20,50):
        for d in (0,8):
            part=[r for r in rows if r['h']==h and r['delay']==d]
            gap=np.array([r['gray']-r['green'] for r in part]).reshape(12,3)
            err=np.array([r['rmse'] for r in part])
            stats[f'h{h}_d{d}']=dict(signed_gap=float(gap.mean()),above_4deg=int((gap.mean(1)>4).sum()),
                     arm=float(np.sqrt((err[:,:6]**2).mean())),j7=float(np.sqrt((err[:,6]**2).mean())))
    live=[]
    with np.load('gray_diag.npz') as z:
        for name,x,s in zip(z['names'],z['images'],z['states']):
            if not name.endswith('_real'):continue
            item=(x,norm('state',s),np.int32(10),1,np.zeros((50,32),np.float32))
            pairs=np.stack([predict([item,item],[0]*4,seed)[0,:,-1,0] for seed in range(80,88)])
            live.append(dict(name=str(name),gray=float(pairs[:,0].mean()),green=float(pairs[:,1].mean())))
    publish(folder/'branch.json',dict(stats=stats,rows=rows,live=live))
    print('branch result',folder,stats,live,flush=True)
def main():
    val=Data('val')
    allresults={}
    for i in [0,*steps]:
        folder=here/'snapshots'/str(i)
        folder.mkdir(exist_ok=True,parents=True)
        g,p,sh=load(i)
        verify=routines_eval(g)
        validate(p,None,verify,val,4,folder,i)
        marker.touch()
        branch_eval(g,p,val,folder)
        h=json.loads((folder/'holdout.json').read_bytes())
        b=json.loads((folder/'branch.json').read_bytes())
        allresults[i]=dict(arm=h['arm_deg_rmse'],gripper=h['gripper_rmse'],memory=h['full'],stats=b['stats'],live=b['live'])
        publish(here/('comparison_'+str(i)+'.json'),allresults)
        del verify,p,g,sh
        gc.collect()
    print('EVAL DONE',time.ctime(),flush=True)
if __name__=='__main__':
    with sharding.set_mesh(mesh):main()

