"""Event-level supervision for fixed-goal OpenPI. Never call this teacher in inference."""
from pathlib import Path
import os, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from task import COLORS,GOAL,summary
ROOT=Path(os.environ['MEM_META']) if 'MEM_META' in os.environ else None
import itertools,random,json
def targets(m,observed):
    # Data supervision only. Never called by rollout.
    after=list(m) if not all(m) else [0]*4
    if observed is not None:after[observed]=1
    valid=[int(i!=observed if all(after) else not after[i]) for i in range(4)]
    return after,valid

def generate(part,examples):
    pool=[[x['idx'] for x in examples if x['split']==part and x['color']==c] for c in COLORS]
    rng=random.Random(629)
    result=[]
    for rep in range(min(map(len,pool))):
        for order in itertools.permutations(range(4)):
            m=[0]*4
            get=lambda c:pool[c][rng.randrange(len(pool[c]))]
            prev=None;event=None
            # Include a cross-group action. No example spans raw recording boundaries.
            for tick in range(5):
                new,valid=targets(m,prev)
                choice=order[tick] if tick<4 else order[0]
                assert valid[choice]
                next_clip=get(choice)
                result.append(dict(goal=GOAL,source=part,previous=m,feedback_clip=event,
                   target_summary=new,teacher_distribution=[v/sum(valid) for v in valid],
                   teacher_intent=choice,motion_episode=next_clip))
                m=new;prev=choice;event=next_clip
    assert len({r['goal'] for r in result})==1
    return result

def create(part):
    if ROOT is None: raise ValueError('Set MEM_META before generating training labels')
    examples=json.loads((ROOT/'provenance.json').read_text())['examples']
    result=generate(part,examples)
    with (ROOT/(part+'_fixed.jsonl')).open('w',encoding='utf8') as f:
        for r in result:f.write(json.dumps(r)+'\n')
    print(part,len(result),'rows')
    return result

if __name__=='__main__':
    create('train')
    create('val')
