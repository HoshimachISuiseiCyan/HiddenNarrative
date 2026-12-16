"""Compare fixed prior and recalibrated models on identical original and additional test rows."""
import sys,json,joblib
from pathlib import Path
from collections import Counter
from fetch import ROOT,digest
sys.path.insert(0,str(ROOT.parents[1]))
import review_data as rd
import training_job as jobs
import training_plan as plans
import pool_scores
from spans.model import read_posts, DATA
PREV='20261214-174556-2fd3beb5'
def load(p):
    return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
    if p.exists() and load(p)!=x:raise ValueError(f'Results exist and differ: {p}')
    if not p.exists():p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def breakdown(rows):
    extra=[r for r in rows if r['id'].startswith('v3-')]
    earlier=[r for r in rows if not r['id'].startswith('v3-')]
    assert len(earlier)==690 and len(extra)==len(read_posts(DATA/'test',True))-690
    return dict(all=rd.stats(rows),earlier=rd.stats(earlier),extra=rd.stats(extra),
                extra_sources={s:rd.stats([r for r in extra if r['corpus']==s]) for s in sorted({r['corpus'] for r in extra})})
def main(stage):
    manifest=load(ROOT/'manifest.json')
    for n,v in {**manifest['old_files'],**manifest['outputs']}.items():assert digest(DATA/n)==v
    status=jobs.status()
    assert status['state']=='done'
    v=rd.current_version()
    assert v==status['version']
    m=joblib.load(jobs.HEAD)
    locked=load(jobs.JOBS/PREV/'manifest.json')
    plan=plans.build(m)
    if plan['entries']!=locked:raise ValueError('Training rows changed since the previous run')
    kp=rd.signature(rd.files('test'))
    rows,stats=rd.first_test(m)
    part=breakdown(rows)
    info=dict(version=v,run=status['run'],test_key=kp,training=m['training_counts'],dev_n=m['dev_n'],
              cut=m['cut'],dev_f1=m['dev_f1'],metrics=part,spans=stats['spans'])
    if stage=='before':
        assert status['run']==PREV and m['dev_n']==187
        assert all(load(jobs.JOBS/PREV/'metrics.json')[k]==a for k,a in part['earlier'].items())
        rd.save_history(v,stats,kp,m)
        save(ROOT/'before.json',info)
    else:
        d=jobs.JOBS/status['run']
        prior=load(ROOT/'before.json')
        assert prior['test_key']==kp and prior['version']==jobs.version(d/'previous.joblib')
        assert load(d/'manifest.json')==locked
        assert m['training_digest']==plan['digest'] and m['dev_n']==len(read_posts(DATA/'dev',True))
        assert load(d/'metrics.json')==stats
        info['seed_only']=breakdown(load(d/'seed_predictions.json'))
        cached=pool_scores.read()
        assert cached['version']==v and cached['fingerprint']==rd.cache_key('unlabeled',m)
        assert len(cached['predictions'])==len(read_posts(DATA/'unlabeled'))
        info['pool']=dict(Counter(pool_scores.group(p['score']) for p in cached['predictions']))
        save(ROOT/'after.json',info)
    print(stage,info['run'],m['dev_n'],m['cut'],m['dev_f1'],part['all'])
if __name__=='__main__':main(sys.argv[1])
