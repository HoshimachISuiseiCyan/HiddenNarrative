"""Select evaluation candidates without loading any model, pseudo-vote or prediction."""
import csv, json, re, sys
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from fetch import ROOT,DROP,digest
sys.path.insert(0,str(ROOT.parents[1]))
from spans.model import DATA,candidates,initials,text_key,check_sets
from prepare_data import key
NAME='holdout_v3.jsonl'
SCCD=ROOT.parent/'expansion_v2/sccd/comments.csv'
def read(p):
    return json.loads(p.read_text('utf-8-sig'))
def lines(p):
    with p.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():yield json.loads(line)
def csvrows(f,encoding='utf-8-sig'):
    with f.open(encoding=encoding,newline='') as fp:
        yield from csv.DictReader(fp)
def old():
    return {s:[r for f in sorted((DATA/s).glob('*.jsonl')) if f.name!=NAME for r in lines(f)]
            for s in ('train','unlabeled','weak','dev','test')}
def terms(t):
    return [initials(t[a:b]) for a,b in candidates(t)]
def norm(t):
    return ''.join(c for c in text_key(t) if c.isalnum())
def template(t):
    for a,b in reversed(candidates(t)):t=t[:a]+'@'+t[b:]
    s=text_key(t)
    return s if len(s)>=5 else ''
def nice(t):
    return 4<=len(t)<=138 and len(norm(t))>=4 and not DROP.search(t) and bool(re.search('[一-鿿]',t)) and 1<=len(terms(t))<=3
def grams(s):return {s[i:i+3] for i in range(len(s)-2)}
class Gate:
    def __init__(self):
        self.seen=set()
        self.keys=set()
        self.patterns=set()
        self.parts=defaultdict(set)
    def add(self,t):
        u=norm(t)
        self.keys.add(key(t))
        self.patterns.add(template(t))
        self.seen.add(u)
        if len(u)>=7:
            for gram in grams(u):self.parts[gram].add(u)
    def collision(self,t):
        u=norm(t)
        if key(t) in self.keys or u in self.seen:return 'same'
        h=template(t)
        if h and h in self.patterns:return 'pattern'
        if len(u)<7:return None
        overlap=Counter(v for g in grams(u) for v in self.parts.get(g,()))
        for v,ct in overlap.items():
            if ct>=max(2,.35*(len(u)-2)) and min(len(u),len(v))>=.8*max(len(u),len(v)) and SequenceMatcher(None,u,v,autojunk=False).ratio()>=.875:
                return 'near'
def hashgroup(x):
    return sha256(x.encode()).hexdigest()[:16]
def corpus():
    for split in ('dev','test'):
        for i,r in enumerate(csvrows(ROOT/(split+'.csv'))):
            t=r['TEXT'].strip()
            if nice(t):
                yield dict(text=t,uid='C'+split[0]+str(i),origin='COLD',split=split,
                           upstream=dict(label=int(r['label']),topic=r['topic'],fine=r.get('fine-grained-label')))
    for i,r in enumerate(csvrows(ROOT/'roles.csv','gb18030')):
        t=r['Clean Text'].strip()
        case=r['Case_category']
        if nice(t):
            yield dict(text=t,uid='W'+str(i),origin='微博角色',split='test' if case=='ryz_entertainment' else 'dev',
                       upstream=dict(role=r['Particiant Role'],case=case))
    for i,r in enumerate(csvrows(SCCD)):
        t=r['comment_content'].strip()
        g=hashgroup(r['post_id'])
        if nice(t):
            yield dict(text=t,uid='S'+str(i),origin='SCCD',split='test' if int(g,16)%4==0 else 'dev',
                       upstream=dict(session=g,label=r['label']))
    for shard in (1,3):
        for i,g,t in lines(ROOT/f'comments-{shard}.jsonl'):
            if nice(t) and len(t)<=31:
                yield dict(text=t,uid=f'F{shard}-{i}',origin='贴吧',split='test' if int(g,16)%10<3 else 'dev',
                           upstream=dict(thread=g))
# Review queues only. These hints have no role in inference or label assignment.
CORE=set('sb fw nt nc zz rz sjb lj cnm nmsl qnmd nmd mlgb mmp cnmb wdnmd nm wdnm nmlgb dnmd nmb nmsb nmh mdzz nmlb rnmd rnm rsndm lkd xdz csb dsb cnmd cnmlgb gdx cnmbd xsb qnm qnmlgb wnmb nmn nmlgbd bz rsnm gnmd nmp ntm cnmsl nmlgc xnc xnt ntml jntm qnmlb nmsla qnmb nmsle wcnm wcnmd sbt gz sbg ncg ntb sbsb nmbd jn cnmm ctm knmb snm sx'.split())
AUX=set('xxn cs cjb bb ex mb tm tmd jb byd bt sj sz ry xxw ylg zzj sm cn xjb bt xxs sgb'.split())
SAFE=set('id gdp ok lol nba cba vip up game ip qq wechat wtf cp lgd lpl pua hr hiv lgbt lgbtq dna lz app cn edg mv bgm pro ps md jpg png mp ppt usb atm gkd hxd email show see pc gtx gpt microsoft air bbc wifi doge aabb cpu gpu ai bug bl jk team english pptx vs video tv gif omg diy ntr iphone ios steam vivo ipad mini mac google xd dlc vr lol mvp kit pdf pm gm xhs yyds mix go cd kfc play buff talk city kg top tnt kg off old sms aoe ad apk ios asmr win'.split())
def queue_name(r):
    t=r['text'];codes=set(terms(t))
    src=r['origin'];part=r['split']
    if src=='贴吧':
        if len(terms(t))>1:
            if codes & CORE or len(codes & AUX)>1:return 'multi'
            return
        if codes & CORE:return 'base'
        if codes & AUX:return 'more'
        if codes <= SAFE and len(t)<=22:return 'plain'
        return
    if codes & (CORE|AUX):return 'social'
    if (src=='COLD' and r['upstream']['label']==0) or (src=='SCCD' and r['upstream']['label']=='Non-CB'):
        return 'original'+src
    if src=='微博角色' and len(t)<=35:return 'roles'
    if src in ('COLD','SCCD') and len(t)<=48:return 'other'
def main():
    older=old()
    protected=Gate()
    threads=set()
    s_ids={a['id'] for rows in older.values() for a in rows if a['id'].startswith('v2-S')}
    prior_sessions={hashgroup(r['post_id']) for i,r in enumerate(csvrows(SCCD))
                    if 'v2-S'+str(i) in s_ids}
    for rows in older.values():
        for r in rows:
            protected.add(r['text'])
            protected.keys.add(r.get('family'))
            if r.get('original'):protected.add(r['original'])
            if 'thread' in r.get('upstream',{}):threads.add(r['upstream']['thread'])
    for r in read(ROOT.parent/'pcr.json'):protected.add(r['text'])
    for r in lines(ROOT.parent/'origin_spans.jsonl'):protected.add(r['text'])
    # Preserve the parent functions' original dev/test families independently of COLD's own dev/test.
    for p in ('dev','test'):
        for r in csvrows(ROOT.parents[2]/f'data/{p}.csv'):
            protected.add(r['text'])
            if r['original']:protected.add(r['original'])
    for f in (ROOT.parents[3]/'function1/data/test').glob('*.jsonl'):
        for r in lines(f):protected.add(r['text'])
    for r in csvrows(ROOT.parents[3]/'数据集/COLDataset-main/COLDataset/train.csv'):
        if candidates(r['TEXT']):protected.add(r['TEXT'])
    grouped=defaultdict(list);excluded=Counter()
    for r in sorted(corpus(),key=lambda a:(a['origin']=='贴吧',key(a['text']),a['uid'])):
        if r['upstream'].get('session') in prior_sessions or r['upstream'].get('thread') in threads:
            excluded['old_group']+=1;continue
        label=queue_name(r)
        if not label:continue
        t=r['text']
        block=protected.collision(t)
        if block:
            excluded[block]+=1;continue
        protected.add(t)
        grouped[r['split']+'_'+label].append(r)
    print('excluded',excluded)
    for name,rows in sorted(grouped.items()):
        print(name,len(rows),Counter(x for r in rows for x in terms(r['text'])).most_common(8))
    dest=ROOT/'queues.json'
    if dest.exists() and read(dest)!=grouped:raise ValueError('Candidate order or source changed')
    dest.write_text(json.dumps(grouped,ensure_ascii=False,separators=(',',':')),encoding='utf8')
if __name__=='__main__':
    main()
