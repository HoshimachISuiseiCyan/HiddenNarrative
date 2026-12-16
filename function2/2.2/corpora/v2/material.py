import json
from extend import HERE, DATA, lines, part, read, key, digest, save
from collections import Counter
from spans.model import read_posts, check_sets

def supplement():
    path=HERE/'queue.jsonl'
    if digest(path)!='e5c019002a3e163e1c0df3143e142cf0545d8c0b3ce35ec75ebd26267e302544':
        raise ValueError("审阅序号已经变化，需要重新核对。")
    record=read(HERE/'review.json')
    assert not (set(record['pos']) & set(record['neg']))
    for i,(uid,g,t,m) in enumerate(lines(path)):
        assert part(g)=='train'
        if i not in record['pos']+record['neg']:continue
        if i in record['neg']:m=[]
        yield dict(id='22-'+uid,text=t,spans=[[a,b] for a,b,y in m],
                   expansions={t[a:b]:y for a,b,y in m},source='贴吧 · 第二批 AI 复核',
                   upstream=dict(dataset='Tieba',thread=g),family='tieba:'+g,
                   selection=['v2',i],annotation='ai_review')

if __name__=='__main__':
    rows=list(supplement())
    print(Counter(bool(r['spans']) for r in rows))
    from suggest import stable,template,hashed,compare
    from rapidfuzz import process,fuzz
    frozen=read(HERE.parent/'v1'/'reserved.json')
    phrases=(HERE/'contrast.txt').read_text(encoding='utf-8-sig').splitlines()
    for i,text in enumerate(phrases,1):
        rows.append(dict(id=f'22-L-{i:03}',text=text,spans=[],source="对照 · AI 编写",
                    annotation="synthetic_negative",family=key(text),upstream=dict(dataset="AI contrast")))
    held=[r for split in ('dev','test') for r in read_posts(DATA/split)]
    stay={r['upstream'].get('thread') for r in held}
    old=set(frozen['texts'])
    old_tpl=set(frozen['templates'])
    normalized=[stable(t) for r in held for t in (r['text'],r.get('original')) if t]
    shapes={template(t) for r in held for t in (r['text'],r.get('original')) if t}
    for r in rows:
        t=r['text']
        assert hashed(stable(t)) not in old
        assert hashed(template(t)) not in old_tpl
        assert template(t) not in shapes
        assert not process.extractOne(stable(t),normalized,scorer=fuzz.ratio,score_cutoff=90)
        assert 'thread' not in r['upstream'] or r['upstream']['thread'] not in stay
        for x,y in r.get('expansions',{}).items():assert compare(x,y)[0]
    target=DATA/'train'/'extra_v2.jsonl'
    if target.exists():
        assert list(lines(target)) == rows, "增补分区已变化"
    save(HERE/'supplement.jsonl',rows)
    check_sets(list(lines(DATA/'train'/'import_v1.jsonl'))+rows,read_posts(DATA/'unlabeled'),
               read_posts(DATA/'weak'),read_posts(DATA/'dev'),read_posts(DATA/'test'))
    print('OK', len(rows))
