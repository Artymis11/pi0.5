"""Local-only preparation. No actuator or remote IO."""
from adapter import *
import ast, csv, shutil, sentencepiece, time
import os
expert=Path(os.environ['MEM_META'])
tokenizer=Path(os.environ['TOKENIZER'])
assert sha(tokenizer)==TOK
sp=sentencepiece.SentencePieceProcessor(model_proto=tokenizer.read_bytes())
prompts=[f'Press the {c} button and return home.' for c in COLORS]
def ids(p,state):
    values=np.digitize(state,bins=np.linspace(-1,1,257)[:-1])-1
    return sp.encode('Task: '+p+', State: '+' '.join(map(str,values))+';\nAction: ',add_bos=True)
slot=None
for state in np.random.default_rng(42).uniform(-1.1,1.1,(64,32)):
    allids=np.asarray([ids(pr,state) for pr in [FIXED]+prompts])
    cols=np.flatnonzero((allids!=allids[0]).any(0))
    assert cols.tolist()==[5] and len(set(allids[:,5]))==5
    d=allids[:,5].tolist()
    if slot is None:slot=d
    assert slot==d
print('verified slot 5',slot)
codes=training_codes(expert/'train_fixed.jsonl')
assert len(codes)==2760
manifest=Path(os.environ['MEM_DATA'])/'conversion_manifest.json'
assert sha(manifest)==json.loads((expert/'provenance.json').read_bytes())['manifest_sha256']
splits=json.loads(manifest.read_bytes())['splits']
vocab=sorted(slot[1:])
def pairs(split):
    remap={}
    for ep in splits[split]:
        teacher=ids(ep['task_prompt'],np.zeros(32))[5]
        assert teacher in vocab
        remap[ep['episode']]=vocab.index(teacher)
    examples=[json.loads(line) for line in (expert/(split+'_fixed.jsonl')).read_bytes().splitlines()]
    return [r['teacher_intent'] for r in examples],[remap[r['motion_episode']] for r in examples]
x,y=pairs('train')
t=time.perf_counter()
w,bias=fit(x,y)
dt=time.perf_counter()-t
assert x==codes
artifact=expert/'mapping_candidate.npz'
np.savez(artifact,w=w,bias=bias,token_ids=vocab,slot=5,neutral_id=slot[0],checkpoint=CK,mem=MEM,norm=NORM,tokenizer=TOK)
xv,yv=pairs('val')
a=np.eye(4)[xv]@w+bias
np.testing.assert_allclose(a,np.eye(4)[yv],atol=1e-10,rtol=0)
mock=np.random.default_rng(1217).normal(size=(4,2048)).astype(np.float32)
model=Bridge(artifact,mock)
for i in range(4):np.testing.assert_array_equal(model(i)[0],mock[vocab.index(slot[i+1])])
try:fit([0,1,2],[1,2,3])
except ValueError:pass
else:raise AssertionError('rank check')
report=dict(train_rows=len(x),val_rows=len(xv),val_token_matches=int((np.argmax(a,1)==yv).sum()),fit_sec=dt,
            independent_intents=4,train_episodes=len(splits['train']),val_episodes=len(splits['val']),
            mapping_sha=sha(artifact),test='token coordinates only; no GPU or robot',rank=int(np.linalg.matrix_rank(w,tol=1e-9)))
(expert/'mapping_candidate.json').write_text(json.dumps(report,indent=2))
print(report)

