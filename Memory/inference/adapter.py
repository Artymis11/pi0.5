"""Fit a centered rank-three linear map between two immutable feature spaces."""
from pathlib import Path
import json, hashlib, numpy as np
HERE=Path(__file__).resolve().parent
COLORS=('pink','gray','yellow','green')
FIXED='Press the target button and return home.'
GOAL='Press all four buttons in random order, once each per group. Keep going without consecutive repeats.'
CK='ef461522bc85ca4be3cbee6be25b0d94101439b60fe2f5a35b5e64fecc92e529'
MEM='a393d1e475404236b98af459ef2e7cb80f7502781a566a2e8acd01204b567d3c'
NORM='6e452d39a42ee2c4dd8690ea6eca4b89e9e6b9e55cbfe0e9c42a06866aac3c33'
TOK='8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def training_codes(filename):
    rows=[json.loads(line) for line in Path(filename).read_bytes().splitlines()]
    assert {r['source'] for r in rows}=={'train'}
    assert all(r['goal']==GOAL and r['teacher_distribution'][r['teacher_intent']]>0 for r in rows)
    assert len({r['motion_episode'] for r in rows})==95
    return [r['teacher_intent'] for r in rows]

def fit(codes,teacher,num_ids=4):
    # The embedding table is a fixed linear operator. Solve in its basis,
    # then multiply once by the four real frozen vectors when loading 8810.
    # The intercept carries the common component across all intents.
    x=np.eye(4)[np.asarray(codes,dtype=int)]
    y=np.eye(num_ids)[np.asarray(teacher,dtype=int)]
    if np.linalg.matrix_rank(x)!=4:raise ValueError('Missing intent')
    bias=y.mean(0)
    w,_,_,_=np.linalg.lstsq(x,y-bias,rcond=None)
    if np.linalg.matrix_rank(w,tol=1e-9)!=3:raise ValueError('Collapsed teacher or intent')
    np.testing.assert_allclose(x@w+bias,y,atol=1e-10,rtol=0)
    return w,bias

class Bridge:
    def __init__(self,filename,frozen_embeddings):
        with np.load(filename,allow_pickle=False) as z:
            assert (str(z['checkpoint']),str(z['mem']),str(z['norm']),str(z['tokenizer']))==(CK,MEM,NORM,TOK)
            self.slot,self.neutral_id=int(z['slot']),int(z['neutral_id'])
            w,bias=z['w'],z['bias']
        basis=np.asarray(frozen_embeddings,dtype=np.float64)
        assert basis.shape==(4,2048) and np.isfinite(basis).all() and np.linalg.matrix_rank(basis)==4
        self.weight,self.offset=w@basis,bias@basis
    def __call__(self,choice):
        if not isinstance(choice,(int,np.integer)) or choice not in range(4):raise ValueError(choice)
        return (np.eye(4)[[choice]]@self.weight+self.offset).astype('float32')

