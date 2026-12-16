"""Reproducible candidate screening. Sampling hints are never target labels."""
from collections import defaultdict,Counter
from pathlib import Path
from hashlib import sha256
import csv,json,re,sys
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parents[1]))
from spans.model import DATA,candidates,initials,text_key,read_posts,check_sets
from prepare_data import key,read,lines
from extract_forum import REJECT

def load(name):
    return json.loads((BASE/name).read_text(encoding='utf-8-sig'))
def records(name):
    return [json.loads(s) for s in (BASE/name).read_text(encoding='utf8').splitlines() if s]
def csvrows(name,encoding='utf-8-sig'):
    with (BASE/name).open(encoding=encoding,newline='') as f:
        yield from csv.DictReader(f)
def save(name,rows):
    (BASE/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
def terms(t):
    return [initials(t[a:b]) for a,b in candidates(t)]
def clean(t):
    return (2<=len(t)<=170 and not REJECT.search(t) and not re.search(r'\s{4}|[/\\]{2,}|[\x00-\x1f]|[\x7f-\x9f]|�',t)
            and 0<len(candidates(t))<=4 and len(text_key(t))>=3)
def gather():
    for code,name,part in [('M','media','test'),('W','supplyment','train')]:
        for i,l in enumerate((BASE/f'weibo/weibo_{name}.txt').read_text('utf8').splitlines()):
            fields=l.split('\t')
            if len(fields)<5:continue
            votes=''.join(fields[2:5])
            if votes not in ('000','111'):continue
            yield part,code+str(i),fields[1].strip().replace('USERNAME','某人'),{'votes':votes},int(votes[0])
    for part in ('test','train'):
        for i,a in enumerate(load('toxi/'+part+'.json')):
            yield part,('X' if part=='test' else 'T')+str(i),a['content'],dict(toxic=a['toxic'],expression=a['expression']),a['toxic']
    for part,code in [('test','D'),('eval','E'),('train','B')]:
        for i,a in enumerate(csvrows('ted/'+part+'.csv','gb18030')):
            yield ('dev' if code=='E' else part),code+str(i),a['content'],dict(toxic=a['toxic'],euphemism=a['euphemism']),int(a['toxic'])
    for i,a in enumerate(csvrows('sccd/comments.csv')):
        if a['label']=='CB':
            yield 'train','S'+str(i),a['comment_content'].strip(),dict(label=a['label'],expression=a['expression']),1
    for i,a in enumerate(load('rewrite/ToxiRewriteCN.json')):
        split='test' if key(a['toxic']) in rw_test else 'train'
        t=a['toxic'].split('\nA:')[-1].strip()
        if split=='train' and key(a['toxic']) not in set_reserved:
            yield split,'R'+str(i),t,dict(toxic_words=a['toxic_words']),1

set_reserved=set(lines('reserved.jsonl'))
rw_test={key(t) for r in load('rewrite/test_556.json') for t in (r['toxic'],r['toxic'].split('\nA:')[-1])}
# Only to enrich a review queue. No rule assigns a positive abbreviation.
HINT=set(('sb fw nt nc zz rz sjb lj cnm nmsl qnmd nmd mlgb mmp cnmb wdnmd nm wdnm '
          'nmlgb dnmd nmb nmsb nmh mdzz nmlb rnmd rnm rsndm lkd xdz csb '
          'nms lezi sj cjb nbcs wcnm cnmd smwy smjb sx sz jnr xxs ntml cnmlgb '
          'mzz qnm cnmsl cnmgb cnmbd ncg ntm ncw cssb jntm mlgp gdx nmlp nmbd '
          'dsb xsb wdnmgb nmgb qnmlgb wqnmlgb nsl nml ndd nmdw zzh zzn gnm zznm '
          'nmsla csnm sgb nnsl smfw ntb nmsle cnmmp xnt nmbsl nmslm ntp wcnmd').split())
EXTRA=set('tm tmd nnd wc tnnd md jb bb ex yy pua xxn dddd xjp nmmp nb lz ntmd cn tmlgb xm yygq mlg bzd fz ry wxn txl ylg woc wdn mlbd cs xjb ntn zzzq nmlgbd tmb'.split())
def old_rows(part):
    return [json.loads(line) for path in sorted((DATA/part).glob('*.jsonl')) if not path.name.startswith('expansion_v2')
            for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]

def template(t):
    for a,b in reversed(candidates(t)):
        t=t[:a]+'@'+t[b:]
    t=text_key(t)
    return t if len(t)>=5 else ''
def review_sets():
    groups=defaultdict(list)
    existing=[r for part in ('train','test','dev','unlabeled','weak') for r in old_rows(part)]
    blocked={k for r in existing for k in (key(r['text']),r.get('family'),key(r.get('original','')))}
    blocked.update(lines('reserved.jsonl'))
    blocked.update(key(x['text']) for x in read('pcr.json'))
    blocked.update(rw_test)
    templates={template(r['text']) for r in existing}
    def admit(t):
        h=key(t)
        if h in blocked:return False
        k=template(t)
        if k and k in templates:return False
        blocked.add(h)
        if k:templates.add(k)
        return True
    for part,uid,t,meta,vote in sorted(gather(),key=lambda row:({'test':0,'dev':1,'train':2}[row[0]],'RMWXTBEDS'.index(row[1][0]))):
        if not clean(t) or not admit(t):continue
        ts=set(terms(t))
        row=dict(uid=uid,text=t,meta=meta,part=part)
        if not vote:
            if not (ts & (HINT|EXTRA)) and re.search('[一-鿿]',t):
                groups['negative'+uid[0]].append(row)
            else:
                groups['ambiguous'].append(row)
        elif ts & HINT or uid[0]=='R' and any(terms(w) for w in meta['toxic_words']):
            groups['inspect'+uid[0]].append(row)
        elif ts & EXTRA:
            groups['alternate'+uid[0]].append(row)
        else:groups['other'+uid[0]].append(row)
    forum=defaultdict(list)
    for shard in [6,0]:
        for i,g,t in records(f'forum/comments-{shard}.jsonl'):
            part='test' if shard==6 or int(g,16)%10==0 else ('dev' if int(g,16)%10==1 else 'train')
            forum[part].append((shard,i,g,t))
    assigned={}
    for part in ('test','dev','train'):
        for shard,i,g,t in sorted(forum[part],key=lambda r:key(r[3])):
            if assigned.setdefault(g,part)!=part or not clean(t) or not admit(t):continue
            ts=set(terms(t))
            row=dict(uid=f'F{shard}-{i}',text=t,meta={'thread':g},part=part)
            groups['forum'+part].append(row)
            if len(ts)==1 and len(t)<=33:
                category='single' if ts & HINT else ('stress' if ts & EXTRA else 'other')
                groups[category+part].append(row)
    return groups
if __name__=='__main__':
    groups=review_sets()
    print({k:len(v) for k,v in groups.items()})
    (BASE/'queue').mkdir(exist_ok=True)
    for k,v in groups.items():save('queue/'+k+'.jsonl',v)
