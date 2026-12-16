"""Read-only checks for the v2 corpus and the active release. Run in the 2.1 venv."""
import json,sys
from collections import Counter
import joblib
from fetch import BASE,digest
from select_data import DATA,load,read_posts,check_sets,terms,key
import training_job as jobs
import training_plan as plans
import pool_scores
import review_data as rd

def check_corpus():
    manifest=load('manifest.json')
    for paths,root in [(manifest['scripts'],BASE),(manifest['outputs'],DATA),(manifest['original'],DATA)]:
        for name,value in paths.items():assert digest(root/name)==value,name
    for name,src in load('sources.json').items():assert digest(BASE/name)==src['sha256'],name
    rows={s:read_posts(DATA/s,s!='unlabeled') for s in ('train','unlabeled','weak','dev','test')}
    check_sets(*rows.values())
    forbidden=set(json.loads(line) for line in (BASE.parent/'reserved.jsonl').read_text('utf8').splitlines())
    forbidden.update(key(a['text']) for a in load('../pcr.json'))
    groups={}
    refs={s:[] for s in rows}
    for s,ls in rows.items():
        for a in ls:
            if not a['id'].startswith('v2-'):continue
            refs[s].append(a)
            assert terms(a['text']) and a['family']==key(a['text'])
            if s in ('train','unlabeled'):assert a['family'] not in forbidden
            meta=a['upstream']
            if s=='unlabeled':assert a['spans'] is None and set(meta)=={'thread'}
            if 'thread' in meta:
                part='train' if s=='unlabeled' else s
                assert groups.setdefault(meta['thread'],part)==part
            if a['corpus'] in 'MW':
                assert meta['votes'] in ['000','111']
                if a['spans']:assert meta['votes']=='111'
            if a.get('annotation')=='原标签负例迁移':
                assert a['spans']==[] and (meta.get('votes')=='000' or str(meta.get('toxic'))=='0')
            if a.get('annotation')=='原词对齐':
                assert all(a['text'][l:r] in meta['toxic_words'] for l,r in a['spans'])
    assert Counter(groups.values())==manifest['thread_counts']
    assert sum(a['corpus'] in 'WTR' for a in refs['train'])==1446
    assert sum(a['corpus']=='W' for a in refs['train'])==1327
    print('Sources, hashes, spans, votes and splits OK')
    print('Posts', {s:len(ls) for s,ls in rows.items()})
    return rows
def check_release(rows):
    v=rd.current_version()
    b=joblib.load(jobs.HEAD)
    plan=plans.build(b)
    assert b['training_digest']==plan['digest']
    assert b['training_counts']==plans.counts(plan['entries'])
    predictions,metrics=rd.first_test(b)
    assert metrics['n']==len(rows['test'])
    cache=pool_scores.read()
    assert cache['fingerprint']==rd.cache_key('unlabeled',b) and cache['version']==v
    assert len(cache['predictions'])==len(rows['unlabeled'])
    print('Pool',Counter(pool_scores.group(p['score']) for p in cache['predictions']))
    baseline=load('baseline.json')
    # 首版基线只覆盖初始文件与第二批。扩充文件由各自的清单锁定。
    locked=load('manifest.json')
    paths=[DATA/name for name in [*locked['original'],*locked['outputs']] if name.startswith('test/')]
    assert baseline['test_key']==rd.signature(paths)
    original_ids=[a['id'] for a in baseline['rows']]
    original_set=set(original_ids)
    assert [a['id'] for a in predictions if a['id'] in original_set]==original_ids
    if jobs.status()['version']==v:
        saved=json.loads((jobs.JOBS/jobs.status()['run']/'metrics.json').read_text('utf8'))
        assert saved==metrics
    print('Result',b['training_counts'],rd.stats(predictions))
    print('Only new posts',rd.stats([a for a in predictions if a['id'].startswith('v2-')]))
if __name__=='__main__':
    rows=check_corpus()
    if '--corpus-only' not in sys.argv:check_release(rows)
