"""构建函数 2.2 的固定首版。默认只演练，发布前校验应用读取结果。"""
import argparse
from collections import Counter, defaultdict
import json
import random
import re
from tempfile import TemporaryDirectory
from rapidfuzz import process, fuzz
from queue_review import part, safe
from suggest import (ROOT, SRC, HERE, clean, hashed, key, stable, template, marks, compare,
                     read, rows, lines, save, digest, DIRECT, EXTRA, acceptable)
from spans.model import check_sets, read_posts

SPLITS=('test','dev','train')
FILES=(*SPLITS,'weak','unlabeled')
# 上下文不足、可能跨词、原写和语气助词一律不自动报正。
AMB_WORDS=re.compile(r'关键人|执剑人|拖拉机|免费午|非物质|费无法|认知障|父母沟|情况|本蛋|二比[一二三四五六七八九零]|一头二臂|土木狗|三头六臂|[几多少]笔|咋总[是有在]|拉基米|除非|而获|雪花|大剑|生物|新生|出生[点证明率儿前后时那了于]|[会又重新生要想孩才快]出生|[没才刚]生|地球|宝宝|妈妈|生育|语录|这句话|叫做|被称|说我是|骂|外号|有个词|有没有可能|不是|不要|别叫|图片|头像|背景|这[句种个]话|言论|口号|服务器|衣服|辣鸡[肉翅腿]|老摊|[那这什]么?啥狗|弱[支质智纸志]|若[纸至智只]节|话题|标题|特效|大智|这两个字|说法|打字|叫啥|一种|啥比[赛喻较例]|人家不|撞[到见]|比[较赛喻]|斯基|中学|这首|衣服|这种事|怎么读|变成|输入法')
LITERAL=re.compile('出生[于地证年月日率人口]|[年月日刚从未]出生|出生日期|宝宝出生|出生点|初生牛犊|司马[光懿迁师相昭]|诸葛亮|大司马|司马氏|[漫满]天飞舞|[风空]中飞舞|蝴蝶飞舞|随风飞舞|飞屋环游|一口老痰|[有没]啥必要|你马上|你麻烦|福建人|辣鸡[翅腿]|拖拉机|免费午餐|关键人|认知障碍|非物质|父母沟通|执剑人|弗拉基|除非[无物]|啥比[较赛喻]|见人就|人见人|[有没]意思吗')
SUSPECT=re.compile('玛|艹|🐴|伲|尼[妈码]|特么|踏马|他马|牛魔|[傻沙莎纱啥杀鲨煞][贝呗杯叉蓝卵叼掉雕勾狗缺]|哈[皮批]|小仙女|去鼠|私募|神[精金]|[去该赶]似|[泥尼你]嘛|麻痹|码的|吗的|马的|死马|司马|[煞莎纱]布|尼玛|[苟勾]叫|你爹|你吗|吗的|[撒洒傻][鼻必]|若至|[滚衮]粗|煞风|[蠢纯]竹')
def clear(t):
    return not EXTRA.search(t) and not SUSPECT.search(t)

def official():
    # 相同底稿若同时被两个来源分到不同集合，所有冲突分区均舍弃。
    ownership=defaultdict(set)
    bank=defaultdict(list)
    for s in SPLITS:
        for i,r in enumerate(rows(SRC/f'cold_{s}.csv'),1):
            t=r["TEXT"].strip()
            ownership[stable(t)].add(s)
            bank[s,'cold'].append((i,t,int(r['label']),None))
        orig={r['new_id']:r for r in rows(SRC/f'orig_{s}.csv')}
        for r in rows(SRC/f'hed_{s}.csv'):
            a=orig[r['id']]
            x,t=a['TEXT'].strip(),r['TEXT'].strip()
            ownership[stable(x)].add(s)
            ownership[stable(t)].add(s)
            if not (r['label']==a['label']=='0' and len(t)==len(x)):continue
            changes=[(u,v) for u,v in zip(t,x) if u!=v]
            if 1<=len(changes)<=3 and all(compare(u,v)[0] for u,v in changes):
                bank[s,'hed'].append((r['id'],t,0,x))
    return ownership,bank

class Corpus:
    def __init__(self):
        checks={"queue.json":"7419a0f0e92b831c01d9df2c6c3d35db777925d8d36debf3e77b02eaf2969cba",
                "candidates.jsonl":"ac5c2d91f06b19a905656a6d61854d900d4313512f984bb5235d7bf2a9f9dc69",
                "reserved.json":"a3a09583a13a73c624c303e2d34647aaf24e49a1da483d2817b2b9277ad4a69f"}
        for name,info in read(HERE/'sources.json').items():
            if name.startswith(('cold_','hed_','orig_','weibo_')):
                checks['source/'+name]=info['sha256']
        for name,sha in checks.items():
            if digest(HERE/name)!=sha:raise ValueError(f"输入发生变化，请重新建立审阅索引 {name}")
        self.rng=random.Random(22022026)
        self.old={k:set(v) for k,v in read(HERE/'reserved.json').items()}
        self.official,self.bank=official()
        self.queues=read(HERE/'queue.json')
        self.decisions=read(HERE/'decisions.json')
        self.reviewed={r[0] for group,d in self.decisions.items()
                       for r in self.queues[group][:d.get('n')]}
        self.seen=set()
        self.templates=set()
        self.prev=[]
        self.out={s:[] for s in FILES}
        self.threads=Counter()
        self.shapes=Counter()
        self.rejections=Counter()
        self.groups=defaultdict(list)
        for u,g,t,v,m in lines(HERE/'candidates.jsonl'):
            s=part(g) if g else 'weibo'
            self.groups[s].append((u,g,t,v,m))
        for group in self.groups.values():self.rng.shuffle(group)
        for bank in self.bank.values():self.rng.shuffle(bank)

    def conflict(self, s, row):
        g=row['upstream'].get('thread')
        if g and (g in self.old['threads'] or part(g)!=s):return '讨论串'
        if g and self.threads[g]>= (18 if s=='train' else 6):return '讨论串上限'
        for t in [row['text']]+([row['original']] if 'original' in row else []):
            n=stable(t)
            if len(n)<5 or not clean(t):return '清洗'
            if key(t) in self.seen or n in self.seen:return '同文或同底稿'
            if self.official.get(n,{s})!={s}:return '公开分区冲突'
            if hashed(n) in self.old['texts'] or key(t) in self.old['groups']:return '历史同文'
            shape=template(t)
            if len(shape)>=6 and hashed(shape) in self.old['templates']:return '历史模板'
            if len(shape)>=4 and shape in self.templates:return '重复模板'
            if len(n)>=6 and process.extractOne(n,self.prev,scorer=fuzz.ratio,score_cutoff=90):
                return '跨集合近重复'
        return ''

    def add(self, split, row):
        s=split if split in SPLITS else 'train'
        if why:=self.conflict(s,row):
            self.rejections[why]+=1
            return False
        for t in [row['text']]+([row['original']] if 'original' in row else []):
            self.seen.update([stable(t),key(t)])
            self.templates.add(template(t))
        if g:=row['upstream'].get('thread'):self.threads[g]+=1
        if split in ('weak','unlabeled'):
            # 两处行号、原文、家族相同，池中不含教师答案。
            blank={k:row[k] for k in ('id','text','family','upstream') }
            blank['source']='贴吧 · 公开原帖' if g else 'HED-COLD · 改写帖'
            if 'original' in row:blank['original']=row['original']
            self.out['unlabeled'].append(blank)
        if split!='unlabeled':self.out[split].append(row)
        return True

    def take(self,split,n,it):
        accepted=0
        for row in it:
            if self.add(split,row):accepted+=1
            if accepted>=n:break
        return accepted

    def posts(self, data, mode):
        for u,g,t,v,m in data:
            if u in self.reviewed and mode!='raw':continue
            if mode=='literal':
                if not (len(t)<=42 and LITERAL.search(t) and not EXTRA.search(t) and
                        not DIRECT.search(t) and all(LITERAL.search(t,max(0,a-4),b+5) for a,b,_ in m)):continue
                if marks(LITERAL.sub('',t)) or SUSPECT.search(LITERAL.sub('',t)):continue
                yield self.post((u,g,t,v,m),'贴吧 · 字面用法筛选','literal')
            if mode=='direct':
                if m or len(t)>38 or not DIRECT.search(t) or not clear(t):continue
                yield self.post((u,g,t,v,m),'贴吧 · 原写词对照','direct')
            if mode=='raw':
                yield self.post((u,g,t,v,m),'贴吧 · 公开原帖','raw')
            if mode in ('000','111'):
                if v!=mode or m or not clear(t) or (v=='000' and DIRECT.search(t)):continue
                if v=='111' and not re.search('滚|骗|贱|丑|垃圾|恶心|不要脸|无耻|羞耻|撞死|去死|混蛋|蠢|狗|傻|抄袭|人渣|智障|智商|脑子|废物|有病|没脑|白痴|臭|丢人|卑鄙|戏子|黑心|没脸|脸皮|道歉|闭嘴|猥琐|婊|抄|人品|可耻|造谣|小人|卑劣|脑残|吃屎|窝囊|恶臭|做个人',t):continue
                yield self.post((u,g,t,v,m),'微博 · 三票一致 · '+('非欺凌' if v=='000' else '欺凌原写对照'),'transfer')

    @staticmethod
    def post(raw,source,annotation,positive=False):
        u,g,t,v,m=raw
        upstream={'dataset':'BullyDataset','votes':v} if v else {'dataset':'Tieba','thread':g}
        result=dict(id='22-'+u,text=t,source=source,annotation=annotation,
                    upstream=upstream,family='tieba:'+g if g else key(t),spans=[])
        if positive:
            result['spans']=[[a,b] for a,b,y in m]
            result['expansions']={t[a:b]:y for a,b,y in m}
        return result

    def reviewed_rows(self,s):
        for group in ([s,'hum'] if s=='train' else [s]):
            d=self.decisions[group]
            for i,row in enumerate(self.queues[group][:d.get('n')]):
                if group=='hum' and i not in d['pos']+d['neg']:continue
                if i in d.get('skip',[]):continue
                source='微博 · 三票一致 · AI 复核' if group=='hum' else '贴吧 · AI 复核'
                r=self.post(row,source,'ai_review',i not in d['neg'])
                r['selection']=[group,i]
                yield r

    def cold(self,s,kind,attack=0):
        for uid,t,label,x in self.bank[s,kind]:
            if label!=attack:continue
            if any(not clean(y) or marks(y) or not clear(y) or
                   (not attack and DIRECT.search(y)) for y in (t,x) if y):continue
            if attack and not DIRECT.search(t):continue
            if x:
                yield dict(id=f'22-H-{s}-{uid}',text=t,source='HED-COLD · 非冒犯改写对照',
                           upstream={'dataset':'HED-COLD','offensive':label,'split':s},
                           family=key(x),original=x,spans=[],annotation='pair_transfer')
            else:
                yield dict(id=f'22-D-{s}-{uid}',text=t,source='COLD · '+('原写词对照' if attack else '非冒犯'),
                           upstream={'dataset':'COLD','offensive':label,'split':s},
                           family=key(t),spans=[],annotation='transfer')

    def proposals(self):
        # 只从训练侧已确认的词形学习可用的还原对，避开已排除的候选。
        known={(k,v) for r in self.out['train'] for k,v in r.get('expansions',{}).items()}
        for u,g,t,v,m in self.groups['train']:
            if u in self.reviewed or not m or not acceptable(t,m,False) or not safe(t,m):continue
            if AMB_WORDS.search(t) or LITERAL.search(t) or len(t)>52:continue
            if any((t[a:b],y) not in known or self.shapes[t[a:b]]>=180 for a,b,y in m):continue
            if any(t[a:b] in ('出生','初生','飞舞','二笔','若至','若智','辣鸡','制杖','二臂','啥比','剑人','啥狗','纯猪')
                   for a,b,y in m) and not re.search('你|她|他|[这那][种个群]|楼主|层主|[lL][zZ]|玩意|东西|一群|纯纯|赶紧|有个|[男女]的|这些|这帮|人均',t):continue
            if '出生' in t and not re.search('出生[啊滚狗玩东一]|[个只群些种帮的纯大小真是臭老]出生|出生楼主',t):continue
            r=self.post((u,g,t,v,m),'贴吧 · 自动弱标','weak',True)
            r['reason']='训练侧出现的写法，读音与上下文初筛通过，待人工复核'
            yield r

    def build(self):
        for s in SPLITS:
            train=s=='train'
            forum=self.groups[s]
            wb=self.groups['weibo']
            self.take(s,1000,self.reviewed_rows(s))
            self.take(s,530 if train else 130,self.posts(forum,'literal'))
            self.take(s,980 if train else 205,self.posts(forum,'direct'))
            self.take(s,770 if train else 85,self.posts(wb,'111'))
            self.take(s,6200 if train else 270,self.posts(wb,'000'))
            self.take(s,340 if train else 55,self.cold(s,'cold',1))
            if not train:self.take(s,65,self.cold(s,'hed'))
            size=10200 if train else 1280
            remaining=size-len(self.out[s])
            if remaining>0:self.take(s,remaining,self.cold(s,'cold'))
            if len(self.out[s])!=size:raise ValueError((s,len(self.out[s])))
            print(s,len(self.out[s]),Counter(r['source'] for r in self.out[s]),flush=True)
            if not train:
                self.prev.extend(stable(t) for row in self.out[s] for t in (row['text'],row.get('original')) if t and len(stable(t))>=6)
        for r in self.proposals():
            if self.add('weak',r):self.shapes.update(r['expansions'].keys())
        self.take('weak',650,self.cold('train','hed'))
        self.take('weak',480,self.posts(self.groups['train'],'literal'))
        print('weak',len(self.out['weak']),Counter(r['source'] for r in self.out['weak']),flush=True)
        raw=self.groups['train']
        self.take('unlabeled',5000,self.posts((r for r in raw if r[-1] or EXTRA.search(r[2])),'raw'))
        self.take('unlabeled',20000-len(self.out['unlabeled']),self.posts(raw,'raw'))
        if len(self.out['unlabeled'])!=20000:raise ValueError('池不足')
        for group in self.out.values():self.rng.shuffle(group)
        print('excluded attempts',dict(self.rejections),flush=True)

def validate(data):
    d={s:read_posts(data/s,require_labels=s!='unlabeled') for s in FILES}
    check_sets(d['train'],d['unlabeled'],d['weak'],d['dev'],d['test'])
    ids=[r['id'] for s in (*SPLITS,'unlabeled') for r in d[s]]
    if len(ids)!=len(set(ids)):raise ValueError('重复编号')
    report={}
    for s,items in d.items():
        labeled=s!='unlabeled'
        if not labeled and any(r['spans'] is not None for r in items):raise ValueError('池里有标签')
        if labeled and {bool(r['spans']) for r in items}!={True,False}:raise ValueError('缺正负例')
        for r in items:
            for a,b in r['spans'] or []:
                x=r['text'][a:b]
                if not compare(x,r['expansions'][x])[0]:raise ValueError(r['id'])
        report[s]=dict(n=len(items),positive=sum(bool(r['spans']) for r in items) if labeled else None,
                       negative=sum(r['spans']==[] for r in items) if labeled else None,
                       votes=dict(Counter(r['upstream']['votes'] for r in items if 'votes' in r['upstream'])),
                       source=dict(Counter(r['source'] for r in items)),
                       annotations=dict(Counter(r.get('annotation','raw') for r in items)),
                       sha256=digest(data/s/'import_v1.jsonl'))
    terms=lambda ss:{r['text'][a:b] for s in ss for r in d[s] for a,b in r['spans']}
    training=terms(('train','weak'))
    for s in ('dev','test'):
        report[s]['unseen_surfaces']=len(terms([s])-training)
        report[s]['unseen_spans']=sum(r['text'][a:b] not in training for r in d[s] for a,b in r['spans'])
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    build=Corpus()
    build.build()
    with TemporaryDirectory(dir=HERE) as stage:
        stage=HERE / stage
        for s,items in build.out.items():save(stage/s/'import_v1.jsonl',items)
        report=validate(stage)
        print(json.dumps(report,ensure_ascii=False),flush=True)
        if not args.publish:return
        target=ROOT/'data'
        if any(list((target/s).glob('*.jsonl')) for s in FILES):
            if report!=validate(target):raise ValueError('已有数据，停止覆盖')
        else:
            for s in FILES:
                (target/s).mkdir(exist_ok=True,parents=True)
                (stage/s/'import_v1.jsonl').rename(target/s/'import_v1.jsonl')
        if validate(target)!=report:raise RuntimeError('发布后不一致')
        (HERE/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print('published',target)
if __name__=='__main__':main()
