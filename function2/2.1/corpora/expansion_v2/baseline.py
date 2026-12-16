"""Score the previous release on the expanded test set before re-training."""
import sys,json,joblib
from pathlib import Path
from fetch import BASE,digest
sys.path.insert(0,str(BASE.parents[1]))
from detector import HEAD
import review_data as r
import training_plan as plans
import training_job as jobs
def score(path):
    expected='8b5c190cf1b95dbcb805bd4e89ff985c6684af8f7524b75ce53e5bcd9a620beb'
    if jobs.version(path)!=expected:raise ValueError('需要首版模型。')
    manifest=json.loads((BASE/'manifest.json').read_text('utf8'))
    for name,val in dict(manifest['original'],**manifest['outputs']).items():
        if digest(r.DATA/name)!=val:raise ValueError(name)
    model=joblib.load(path)
    if path==HEAD:print(plans.counts(plans.build(model)['entries']),flush=True)
    kp=r.signature(r.files('test'))
    rows,metrics=r.first_test(model)
    r.save_history(expected,metrics,kp,model)
    dest=BASE/'baseline.json'
    data=dict(version=expected,test_key=kp,metrics=metrics,rows=rows)
    if not dest.exists():dest.write_text(json.dumps(data,ensure_ascii=False),'utf8')
    elif json.loads(dest.read_text('utf8'))['metrics']!=metrics:raise ValueError('基线变化')
    print('evaluated',len(rows),flush=True)
if __name__=='__main__': score(Path(sys.argv[1]) if len(sys.argv)>1 else HEAD)
