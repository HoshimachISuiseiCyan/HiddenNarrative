"""Build new evaluation sets. Does not import the classifier or use any model votes."""
import argparse,os,tempfile
from pathlib import Path
from batch import *
from spans.model import read_posts

def expand(s):
    choices={}
    for item in s.split():
        v,_,positions=item.partition('.')
        limits=v.split('-')
        for i in range(int(limits[0]),int(limits[-1])+1):
            assert i not in choices,(s,i)
            choices[i]=[int(x) for x in positions] if positions else []
    return choices

def samples():
    q=batches()
    for k,groups in read(ROOT/'decisions.json').items():
        seen=set()
        for group in groups:
            yes,no=map(expand,group[:2])
            omit=expand(group[2]) if len(group)==3 else {}
            if k.endswith('_base'):
                # Listed negatives and omissions are exceptions to the reviewed positive ranges.
                assert no.keys() <= yes.keys() and not no.keys() & omit.keys()
                for i in no:del yes[i]
            assert not yes.keys()&no.keys() and omit.keys() <= (yes.keys()|no.keys()),k
            for i in sorted(yes.keys()|no.keys()):
                assert i not in seen
                seen.add(i)
                if i in omit:continue
                r=q[k][i]
                split=r['split']
                meta=r['upstream'].copy()
                t=r['text']
                pos=candidates(t)
                if not pos:raise ValueError(k)
                if i not in yes:pos=[]
                elif yes[i]:pos=[pos[j] for j in yes[i]]
                if '_original' in k:
                    assert not pos and meta['label'] in (0,'Non-CB')
                    tag='原负标签迁移'
                else:
                    tag={'context':'语境对照','multi':'多候选','plain':'普通字母用法'}.get(k.split('_')[1],'逐帖判断')
                    tag='助手标注 · '+tag
                if r['origin']=='COLD':meta['offensive']=meta.pop('label')
                source={'COLD':'COLD','贴吧':'贴吧','微博角色':'微博角色语料','SCCD':'SCCD 微博'}[r['origin']]
                yield split,dict(id='v3-'+r['uid'],text=t,source=source+' · '+tag,
                                 family=key(t),spans=[list(pair) for pair in pos],
                                 upstream=meta,annotation=tag,corpus=r['origin'],selection=[k,i])
def ratings():
    raw=ROOT/'hupu.jsonl'
    assert digest(raw)==read(ROOT/'hupu-source.json')['sha256']
    rows=list(lines(raw))
    seen=set()
    for pos,neg in read(ROOT/'hupu-decisions.json'):
        for vote,indices in [(True,pos),(False,neg)]:
            for i in expand(indices):
                assert i not in seen
                seen.add(i)
                line,t=rows[i]
                loc=candidates(t)
                assert len(loc)==1
                yield dict(id=f'v3-H{line}',text=t,source='虎扑评分 · 助手标注',family=key(t),
                           spans=[list(loc[0])] if vote else [],upstream={'line':line},
                           annotation='助手标注 · 逐帖判断',corpus='虎扑',selection=['ratings',i])

def stats(rows):
    return dict(posts=len(rows),positive=sum(bool(r['spans']) for r in rows),
                negative=sum(not r['spans'] for r in rows),
                spans=sum(len(r['spans']) for r in rows),
                forms=len({initials(r['text'][a:b]) for r in rows for a,b in r['spans']}),
                candidates=sum(len(candidates(r['text'])) for r in rows))
def counts(rows,k):
    return {v:stats([r for r in rows if r[k]==v]) for v in sorted({r[k] for r in rows})}
def check(data,extra):
    check_sets(data['train'],data['unlabeled'],data['weak'],data['dev']+extra['dev'],data['test']+extra['test'])
    oldrows=[r for block in data.values() for r in block]
    ids={r['id'] for r in oldrows}
    keys={h for r in oldrows for h in (key(r['text']),r.get('family'),key(r.get('original','')))}
    oldgroups={r.get('upstream',{}).get('thread') for r in oldrows}
    oldsessions={hashgroup(r['post_id']) for i,r in enumerate(csvrows(SCCD)) if f'v2-S{i}' in ids}
    groups={}
    for split,rows in extra.items():
        for r in rows:
            assert r['id'] not in ids
            ids.add(r['id'])
            assert key(r['text'])==r['family'] and r['family'] not in keys
            keys.add(r['family'])
            assert nice(r['text']) and r['spans']==sorted(r['spans'])
            assert all(tuple(x) in candidates(r['text']) for x in r['spans'])
            m=r['upstream']
            if r['corpus']=='COLD':assert r['id'].startswith('v3-C'+split[0])
            if 'thread' in m:assert m['thread'] not in oldgroups
            if 'session' in m:assert m['session'] not in oldsessions
            for field in ('thread','session','case'):
                if field in m:assert groups.setdefault((field,m[field]),split)==split
    return {f'{s}_{k}':sum(gs==s and gk==k for (gk,_),gs in groups.items())
            for s in extra for k in ('thread','session','case')}

def main(publish):
    for name,meta in read(ROOT/'sources.json').items():assert digest(ROOT/name)==meta['sha256']
    assert digest(SCCD)==read(ROOT.parent/'expansion_v2/sources.json')['sccd/comments.csv']['sha256']
    data=old()
    extra={'dev':[],'test':[]}
    for split,row in samples():
        extra[split].append(row)
    extra['dev'].extend(ratings())
    report={'groups':check(data,extra),'splits':{},'old_files':{},'sources':{},'outputs':{}}
    for s in data:
        for f in sorted((DATA/s).glob('*.jsonl')):
            if f.name!=NAME:report['old_files'][s+'/'+f.name]=digest(f)
    for name in ('fetch.py','sample.py','batch.py','decisions.json','build.py','sources.json','queues.json','ratings.py','hupu-source.json','hupu-decisions.json','hupu.jsonl','../expansion_v2/sccd/comments.csv'):
        report['sources'][name]=digest(ROOT/name)
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        for s,rows in extra.items():
            rows.sort(key=lambda r:r['id'])
            folder=Path(temp)/s
            folder.mkdir()
            out=folder/NAME
            out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8',newline='\n')
            assert read_posts(folder,True)==rows
            if (DATA/s/NAME).exists() and digest(DATA/s/NAME)!=digest(out):raise ValueError('Existing evaluation file differs')
            report['outputs'][s+'/'+NAME]=digest(out)
            info=report['splits'][s]=dict(previous=stats(data[s]),new=stats(rows),total=stats(data[s]+rows),
                                          origin=counts(rows,'corpus'),labels=counts(rows,'annotation'))
            print(s,info['new'],info['total'])
            print('sources',[(k,a['posts'],a['positive']) for k,a in info['origin'].items()])
            print('labels',[(k,a['posts'],a['positive']) for k,a in info['labels'].items()])
            print('most frequent positive forms',Counter(initials(r['text'][a:b]) for r in rows for a,b in r['spans']).most_common(25))
        index=ROOT/'manifest.json'
        if index.exists() and read(index)!=report:raise ValueError('Locked manifest would change.')
        if publish:
            for s in extra:
                if not (DATA/s/NAME).exists():os.replace(Path(temp)/s/NAME,DATA/s/NAME)
            if not index.exists():index.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print(report['groups'],'published' if publish else 'verified without publishing')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--publish',action='store_true')
    main(parser.parse_args().publish)
