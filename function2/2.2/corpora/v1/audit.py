"""复核已落盘的 V1。只读检查，不训练，不修改标注库。"""
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from shutil import copyfile
from itertools import combinations
from rapidfuzz import process, fuzz
from build import FILES, SPLITS, validate, official
from suggest import (HERE, ROOT, SRC, stable, key, hashed, template, lines, read, weibo,
                     rows, digest)
from queue_review import part

def verify(test_plan=True):
    data = ROOT/'data'
    manifest = read(HERE/'manifest.json')
    # 单独核验首版的五份文件，后续批次交给各自的审计及应用总清单检查。
    with TemporaryDirectory(dir=HERE) as temp:
        for s in FILES:
            (Path(temp)/s).mkdir()
            copyfile(data/s/'import_v1.jsonl', Path(temp)/s/'import_v1.jsonl')
        assert validate(Path(temp))==manifest, "与 V1 指纹不符"
    sets = {s:list(lines(data/s/'import_v1.jsonl')) for s in FILES}
    frozen = {k:set(v) for k,v in read(HERE/'reserved.json').items()}
    raw = {}
    for name,info in read(HERE/'sources.json').items():
        if not name.endswith('.zst'):
            assert digest(SRC/name)==info['sha256'],name
    for u,t,v in weibo():
        raw["22-"+u]=(t, v, None)
    for s in SPLITS:
        for i,r in enumerate(rows(SRC/f'cold_{s}.csv'),1):
            raw[f'22-D-{s}-{i}']=(r['TEXT'].strip(),int(r['label']),None)
        orig={r['new_id']:r for r in rows(SRC/f'orig_{s}.csv')}
        for r in rows(SRC/f'hed_{s}.csv'):
            x=orig[r['id']]
            assert r['label']==x['label']
            raw[f'22-H-{s}-{r["id"]}']=(r['TEXT'].strip(),int(r['label']),x['TEXT'].strip())
    # 候选快照按字节固定，可不恢复含用户名和用户 ID 的原始贴吧大文件。
    assert digest(HERE/'candidates.jsonl')=='ac5c2d91f06b19a905656a6d61854d900d4313512f984bb5235d7bf2a9f9dc69'
    for u,g,t,v,m in lines(HERE/'candidates.jsonl'):
        if g:raw['22-'+u]=(t,g,None)
    checks=Counter()
    keys={}
    official_owners,_=official()
    queue=read(HERE/'queue.json')
    for s in SPLITS:
        records=sets[s]+(sets['unlabeled'] if s=='train' else [])
        strings=set()
        shape=set()
        threads=set()
        for row in records:
            t=row['text']
            u=row['upstream']
            g=u.get('thread')
            tag=u.get('votes',u.get('offensive',g))
            assert raw[row['id']]==(t,tag,row.get('original')),row['id']
            checks[u['dataset']]+=1
            if row.get('selection'):
                group,i=row['selection']
                assert queue[group][i][0]==row['id'][3:]
            if g:
                assert g not in frozen['threads'] and s==part(g)
                threads.add(g)
            for x in (t,row.get('original')):
                if not x:continue
                k=stable(x)
                assert k not in strings
                strings.add(k)
                assert hashed(k) not in frozen['texts'] and key(x) not in frozen['groups']
                assert official_owners.get(k,{s})=={s},row['id']
                d=template(x)
                if len(d)>=6:assert hashed(d) not in frozen['templates']
                if len(d)>=4:shape.add(d)
        keys[s]=(strings,shape,threads)
    for a,b in combinations(SPLITS,2):
        for i in range(3):assert not keys[a][i].intersection(keys[b][i]),(a,b,i)
        lo=[n for n in keys[a][0] if len(n)>=6]
        hi=[n for n in keys[b][0] if len(n)>=6]
        for n in hi:
            assert not process.extractOne(n,lo,scorer=fuzz.ratio,score_cutoff=90),(a,b,n)
    print("跨区规范化原文、底稿、模板、讨论串、近重复和历史保留项检查通过。")
    print("按原帖去重的来源数", dict(checks),sum(checks.values()))
    print("三人原票", {s:manifest[s]['votes'] for s in SPLITS})
    if test_plan:
        import training_plan as plans
        import detector
        plan=plans.build(detector.base_model())
        plans.require_ready(plan)
        selected=[e for e in plan['entries'] if not e['skip']]
        print("当前训练清单",plans.counts(plan['entries']),"跳过",len(plan['entries'])-len(selected))
        assert plan['test_count']==len(sets['test']) and len(plan['dev'])==len(sets['dev'])
        print("训练标签",dict(Counter(e['label'] for e in selected)))
    return dict(checks)
if __name__=='__main__':verify()
