"""Export only additional rows. Verify the original and staged data before publication."""
import argparse, json, os, re, tempfile
from pathlib import Path
from difflib import SequenceMatcher
from collections import Counter,defaultdict
from decisions import DECISIONS
from fetch import BASE,digest
from select_data import (DATA,candidates,check_sets,clean,key,load,old_rows,records,
                         save,terms,template,review_sets,gather,rw_test,read_posts,text_key,read,lines)

SRC={'W':'BullyDataset · 游戏等微博','M':'BullyDataset · 媒体微博',
     'T':'ToxiCN','X':'ToxiCN','B':'TED-SCL','D':'TED-SCL','E':'TED-SCL',
     'S':'SCCD','R':'ToxiRewriteCN','F':'贴吧'}
LABEL={'W':'三票一致','M':'三票一致','T':'人工帖标','X':'人工帖标','R':'原词标注',
       'B':'委婉语标注','D':'委婉语标注','E':'委婉语标注','S':'人机协作帖标'}
PARTS=('train','dev','test','unlabeled')
NAME='expansion_v2.jsonl'
def stable(t):
    return ''.join(c for c in text_key(t) if c.isalnum())
def grams(t):
    return {t[i:i+4] for i in range(len(t)-3)}
class Barrier:
    """Block near copies of held-out examples. Extra short strings use exact keys."""
    def __init__(self):
        self.history=set()
        self.canonical=set()
        self.index=defaultdict(set)
    def add(self,r):
        t=r['text']
        self.history.update([key(t),r.get('family')])
        u=stable(t)
        if u:
            self.canonical.add(u)
            if len(u)>=9:
                for g in grams(u):self.index[g].add(u)
    def match(self,t):
        u=stable(t)
        if key(t) in self.history or u in self.canonical:return 'canonical'
        if len(u)<9:return
        shared=Counter(v for g in grams(u) for v in self.index.get(g,()))
        for v,count in shared.items():
            if (count>=max(2,(len(u)-3)*.42) and min(len(u),len(v))>=.85*max(len(u),len(v))
                    and SequenceMatcher(None,u,v,autojunk=False).ratio()>=.90):
                return 'near'
def convert(r,spans,transfer=False):
    t,uid,meta=r['text'],r['uid'],r['meta']
    prefix=uid[0]
    assisted='助手逐帖转标' if prefix!='F' else '助手逐帖标注'
    if transfer:assisted='原标签负例迁移'
    src=SRC[prefix]
    if prefix in LABEL:src+=' · '+LABEL[prefix]
    if prefix=='R' and spans:
        assert all(t[a:b] in meta['toxic_words'] for a,b in spans)
        assisted='原词对齐'
    out=dict(id='v2-'+uid,text=t,source=src+' · '+(assisted if spans is not None else '未标注'),
             family=key(t),upstream=meta,corpus=prefix)
    if spans is not None:out.update(spans=spans,annotation=assisted)
    return out

def proposed(groups):
    taken=set()
    for group,(yes,no) in DECISIONS.items():
        for truth,seq in [(True,yes),(False,no)]:
            for item in seq.split():
                number,_,slots=item.partition('.')
                r=groups[group][int(number)]
                assert r['uid'] not in taken,r['uid']
                taken.add(r['uid'])
                pos=candidates(r['text'])
                if slots:pos=[pos[int(i)] for i in slots]
                yield r['part'],convert(r,[list(x) for x in pos] if truth else [])
    for prefix in 'WMTXBDE':
        for r in groups['negative'+prefix]:
            t=r['text']
            if not re.search('[一-鿿]',t) or re.search(r'_[xX][a-fA-F0-9]{4}_|回复.{0,28}[:：]',t): continue
            if set(terms(t)) & set('mdzz mb bj nmn bz mlgcb rsnm fgsb knmb nmp lyb ctm cnmbd nmlgcb nmslcnmd wnmb nmlgb cnmsb rsndm wnm wdnmn gck'.split()): continue
            yield r['part'],convert(r,[],True)
    for r in groups['forumtrain']:
        if r['uid'] not in taken and not re.search(r'回.{0,2}复.{0,40}[:：]|^回复|^回覆|[\u200b-\u200f]|(\S)\1{8,}',r['text']):
            yield 'unlabeled',convert(r,None)
def counts(rows):
    return dict(n=len(rows),positive=sum(bool(r.get('spans')) for r in rows),
                negative=sum(r.get('spans')==[] for r in rows),
                candidates=sum(len(candidates(r['text'])) for r in rows))
def describe(rows):
    return dict(**counts(rows),sources={s:counts([r for r in rows if r['source']==s]) for s in sorted({r['source'] for r in rows})})
def main(publish):
    for name,v in load('sources.json').items():
        if digest(BASE/name)!=v['sha256']:raise ValueError(name)
    groups=review_sets()
    for name in DECISIONS:
        if groups[name]!=records('queue/'+name+'.jsonl'):raise ValueError(f'{name} 选择顺序发生变化')
    old={s:old_rows(s) for s in PARTS+('weak',)}
    new={s:[] for s in PARTS}
    counts_skip=Counter()
    # Collect source holdouts even if a row had no candidates or was dropped for formatting.
    frozen=Barrier()
    frozen.history.update(lines('reserved.jsonl'))
    frozen.history.update(rw_test)
    for part,uid,t,*_ in gather():
        if part!='train':frozen.add({'text':t})
    for r in read('pcr.json'):frozen.add(r)
    original=Barrier()
    for s,items in old.items():
        for r in items:
            original.add(r)
            if r.get('original'):original.add({'text':r['original']})
    tracker=Barrier()
    thread_splits={}
    order={'test':0,'dev':1,'train':2,'unlabeled':3}
    for part,r in sorted(proposed(groups),key=lambda item:order[item[0]]):
        base='train' if part=='unlabeled' else part
        t=r['text']
        reason=(original.match(t) or tracker.match(t) or (base=='train' and frozen.match(t)))
        if reason:
            counts_skip[part+'_'+reason]+=1
            continue
        thread=r['upstream'].get('thread')
        if thread and thread_splits.setdefault(thread,base)!=base:raise ValueError('跨集合讨论串')
        assert clean(t) and all(tuple(s) in candidates(t) for s in r.get('spans',[])),r['id']
        new[part].append(r)
        tracker.add(r)
    merged={k:rows+new.get(k,[]) for k,rows in old.items()}
    check_sets(*(merged[s] for s in ('train','unlabeled','weak','dev','test')))
    ids=[r['id'] for s in PARTS for r in merged[s]]
    assert len(ids)==len(set(ids))
    for s,rows in new.items():
        assert rows and all(('spans' in r)==(s!='unlabeled') for r in rows)
        if s!='unlabeled':assert any(r['spans'] for r in rows)
    authors=[r for r in new['train'] if r['corpus'] in 'WTR']
    info=dict(added={s:describe(r) for s,r in new.items()},
              totals={s:counts(r) for s,r in merged.items()},excluded=dict(counts_skip),
              authors_train=counts(authors),thread_counts=dict(Counter(thread_splits.values())),
              human_votes={v:counts([r for r in authors if r['upstream'].get('votes')==v]) for v in ('111','000')},
              outputs={},original={},scripts={})
    for f in ['fetch.py','extract_forum.py','select_data.py','decisions.py','build.py','sources.json','forum/comments-0.jsonl','forum/comments-6.jsonl']:
        info['scripts'][f]=digest(BASE/f)
    for s in merged:
        for f in (DATA/s).glob('*.jsonl'):
            if f.name!=NAME:info['original'][s+'/'+f.name]=digest(f)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        for s in PARTS:
            path=Path(tmp)/s
            path.mkdir()
            save(path/NAME,new[s])
            read_posts(path,s!='unlabeled')
            info['outputs'][s+'/'+NAME]=digest(path/NAME)
            if (DATA/s/NAME).exists() and digest(DATA/s/NAME)!=digest(path/NAME):
                raise FileExistsError('扩充文件已有改动，避免覆盖 '+s)
        if (BASE/'manifest.json').exists() and load('manifest.json')!=info:raise ValueError('与已锁定版本不同')
        if publish:
            for s in PARTS:
                if not (DATA/s/NAME).exists():os.replace(Path(tmp)/s/NAME,DATA/s/NAME)
            (BASE/'manifest.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n','utf8')
    for s in PARTS:print(s,counts(new[s]),info['totals'][s])
    print('human sources',info['authors_train'],info['human_votes'])
    print('skipped',counts_skip)
    print('published' if publish else 'dry run')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--publish',action='store_true')
    main(p.parse_args().publish)
