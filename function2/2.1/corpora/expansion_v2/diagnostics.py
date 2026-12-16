"""Re-run the validation-only scale sweep and unseen-initial stress test offline."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
from threadpoolctl import threadpool_limits
import json,sys
from collections import Counter
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parents[1]))
import detector as d
from spans.model import initials,candidates,read_posts,DATA
import training_plan as plans
import training_job as jobs

def codes(t):
    return [initials(t[a:b]) for a,b in candidates(t)]
def fold(code):
    return int(sha256(code.encode()).hexdigest(),16)%5
def metric(tp,fp,fn):
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn))
def regression(engine,plan):
    dev=plan['dev']
    for scale in (1.7,1.25,.85,.5,.25,0.):
        with patch.object(d,'INITIAL_SCALE',scale):
            b=engine.train(plan,publish=False)
        out=engine.predict([r['text'] for r in dev],b)
        counts=Counter((bool(r['spans']),p['vote']==1) for r,p in zip(dev,out,strict=True))
        result=metric(counts[1,1],counts[0,1],counts[1,0])
        assert abs(result['f1']-b['dev_f1'])<1e-7
        yield dict(scale=scale,cut=b['cut'],**result)
def stress(engine,plan):
    # All candidates with the same normalized letters are held out together,
    # including negatives and weak labels. Score each original test position once.
    test=read_posts(DATA/'test',True)
    totals=Counter()
    reports=[]
    for i in range(5):
        def keep(row):
            return all(fold(code)!=i for code in codes(row['text']))
        sub=dict(plan,entries=list(filter(keep,plan['entries'])),teacher=list(filter(keep,plan['teacher'])),
                 dev=list(filter(keep,plan['dev'])))
        b=engine.train(sub,publish=False)
        assert all(fold(code)!=i for code in b['seen_terms'])
        guessed=engine.predict([r['text'] for r in test],b)
        stats=Counter()
        for row,pred in zip(test,guessed,strict=True):
            t=row['text']
            for a,z in candidates(t):
                if fold(initials(t[a:z]))==i:
                    stats[([a,z] in row['spans'],[a,z] in pred['spans'])]+=1
        totals.update(stats)
        reports.append(dict(fold=i,dev=len(sub['dev']),train=len(b['used_keys']),
                            n=sum(stats.values()),**metric(stats[1,1],stats[0,1],stats[1,0])))
        print(reports[-1],flush=True)
    assert sum(totals.values())==sum(len(candidates(r['text'])) for r in test)
    return dict(n=sum(totals.values()),folds=reports,**metric(totals[1,1],totals[0,1],totals[1,0]))
if __name__=='__main__':
    plan=plans.build(None)
    engine=d.Detector()
    with threadpool_limits(limits=2,user_api='blas'):
        report=dict(training_digest=plan['digest'],scale_validation=list(regression(engine,plan)),
                    unseen_stress=stress(engine,plan))
    print(report['unseen_stress']['f1'])
    (BASE/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
