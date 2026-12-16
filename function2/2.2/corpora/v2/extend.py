"""从训练侧尚未使用的帖子增补真实样本，保留独立审阅索引。"""
import sys, random, json
from pathlib import Path
from collections import Counter
from rapidfuzz import process, fuzz
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v1'))
from suggest import ROOT, lines, save, stable, template, compare, acceptable, read, key, digest
from queue_review import part
DATA=ROOT/'data'
V1=HERE.parent/'v1'
def queue():
    used=set()
    held=[]
    count=Counter()
    terms=Counter()
    for s in ('train','dev','test','unlabeled'):
        for r in lines(DATA/s/'import_v1.jsonl'):
            for t in (r['text'],r.get('original')):
                if not t:continue
                used.update([key(t),stable(t),template(t)])
                if s in ('dev','test'):held.append(stable(t))
            if s=='train':
                count.update(r.get('expansions',{}).values())
                terms.update(r.get('expansions',{}).keys())
    rows=[]
    for uid,g,t,v,m in lines(V1/'candidates.jsonl'):
        if not g or part(g)!='train' or not m or len(t)>32:continue
        if len(m)>2 or any(not compare(t[a:b],y)[0] for a,b,y in m):continue
        if key(t) in used or stable(t) in used or template(t) in used:continue
        rows.append((uid,g,t,m))
    random.Random(7722).shuffle(rows)
    def rank(r):
        uid,g,t,m=r
        a,b,y=m[0]
        return (not acceptable(t,m,False),count[y]>10,terms[t[a:b]]>0,len(t)>23)
    rows.sort(key=rank)
    kinds,threads=Counter(),Counter()
    selected=[]
    for uid,g,t,m in rows:
        a,b,y=m[0]
        word=t[a:b]
        if threads[g]>=3 or template(t) in used or stable(t) in used:continue
        if kinds[y]>=14 or kinds[word]>=4:continue
        if process.extractOne(stable(t),held,scorer=fuzz.ratio,score_cutoff=90):continue
        kinds[y]+=1
        kinds[word]+=1
        threads[g]+=1
        used.update([template(t),stable(t)])
        selected.append([uid,g,t,m])
        if len(selected)>=400:break
    return selected
def show(start,end):
    for i,(uid,g,t,m) in enumerate(lines(HERE/'queue.jsonl')):
        if not start<=i<end:continue
        for a,b,y in reversed(m):t=t[:a]+'['+t[a:b]+']'+t[b:]
        print(f'{i}{t}',end='|')
if __name__=='__main__':
    rows=queue()
    save(HERE/'queue.jsonl',rows)
    print(len(rows),digest(HERE/'queue.jsonl'))
    show(0,170)
