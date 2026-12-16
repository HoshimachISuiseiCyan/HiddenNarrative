"""抽样与审阅分开。先按讨论串给出固定分区，再导出各分区内待审核短帖。"""
from suggest import *
import random
BAD=re.compile(r'而获|砸中|而活|见仁|百吃|儿笔|老痰|儿货|老坛|而货|龟头|脑子|苯比|人查|人扎|人眨|老馋|古尔|死[吗嘛]|四[吗嘛]|思[吗嘛]|斯[吗嘛]|[杀傻]掉|司[吗嘛]|去[四寺]|初升|白吃|[他你]吗|老惨|拉几|杀狗|混蛋|彪子|若知|本比|闹钟|去屎|狗屎|苟史|勾史|构史|够史|[咋砸]中|王吧|司马[懿光炎昭迁氏相衷南师家]|大司马|诸葛|[战白]马|寿司|杀[人鸡]|傻子|一口|大智|大愚|大巧|啊?若[至智只]吧|[吧八]的|[你他]麻烦|人机|生[活日存病于前后年月的]|\d+年|一出生|刚出生|[你我他]出生|初生牛|药物|生成|起飞|[他她你我]才出生|飞舞的|蝴蝶|飞机|风中|飘舞|[㊣🐴]|^(?:我|本人)|自己|我的|我真是|别人说|听说|不要|不准|请勿|[之不]是我|不是[个一]|开玩笑|id|[叫称]为|[那之]词|名[字称]|什么叫|不算|他说|你说我|[谐同]音|词汇|[那这]两个字|[吧巴]名|反对|[说喊]我|别说|[父母]亲|[吃喝]饭|[饭菜]店|食品|好吃|面包|火锅|美食|辣子|好喝|爱吃|[点吃]的|炸鸡')
EASYNEG=re.compile('出生[于地证年份前后日期在就时率人口]|[年刚从才月日]出生|初生牛犊|司马[光懿迁炎师相昭]|诸葛|大司马|司马氏|[漫满]天飞舞|[风空]中飞舞|蝴蝶|随风飞舞|飞屋环游|一口老痰|[有没]啥必要|什么意?思吗|此意?思吗|[你他她]马上|[给让帮]你麻烦|你麻烦|我出生|福建人|工[程作]人员|火锅|辣鸡[翅腿]|纱布包|话费|[一两三四]分之[一二三四]|大智若愚|若[智至只][吧⑧]|[那这]个吧|[老新]吧友|弱智吧')
def part(g):
    n=int(g,16)%100
    return 'test' if n<19 else 'dev' if n<38 else 'train'
def safe(t,m):
    return (not BAD.search(t) and all(y not in ('死妈','你妈','去死','狗屎','滚蛋','孤儿','狗叫','神经','母人') for a,b,y in m))
def shortlist():
    rng=random.Random(222201)
    d=defaultdict(list)
    for uid,g,t,v,m in lines(HERE/'candidates.jsonl'):
        if v:
            if v=='111' and m and len(t)<=32:d['hum'].append([uid,g,t,v,m])
            continue
        s=part(g)
        if m and len(t)<=20 and acceptable(t,m,s=='train') and safe(t,m):
            d[s].append([uid,g,t,v,m])
        elif s!='train' and len(t)<=25 and (EASYNEG.search(t) or (not m and DIRECT.search(t) and not EXTRA.search(t))):
            d['neg'+s].append([uid,g,t,v,m])
    used=set()
    out={}
    for split in ['hum','dev','test','train','negdev','negtest']:
        items=d[split]
        if split!='hum':rng.shuffle(items)
        count,threads=Counter(),Counter()
        output=[]
        if split in ('dev','test'):
            items.sort(key=lambda r: not TARGET.search(r[2]))
        if split.startswith('neg'):
            items.sort(key=lambda a: not EASYNEG.search(a[2]))
        for row in items:
            uid,g,t,v,m=row
            k=template(t)
            if stable(t) in used or k in used:continue
            if m and not v and not split.startswith('neg'):
                a,b,y=m[0]
                if count[t[a:b]]>=(68 if split=='train' else 47) or threads[g]>=4:continue
                count[t[a:b]]+=1
            if split.startswith('neg'):
                if threads[g]>=2:continue
                name=EASYNEG.search(t)
                limit=name[0] if name else '?'
                if count[limit]>=12 and limit!='?':continue
                count[limit]+=1
            used.update([stable(t),k]);threads[g]+=1
            output.append(row)
            if len(output)>={'hum':200,'train':750,'dev':550,'test':550,'negtest':145,'negdev':145}[split]:break
        out[split]=output
        print(split,len(items),len(output),count.most_common(5))
    (HERE/'queue.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
def show(group,start,end):
    for i,(_,_,t,v,m) in enumerate(read(HERE/'queue.json')[group][start:end],start):
        if not group.startswith('neg'):
            for a,b,_ in reversed(m):t=t[:a]+'['+t[a:b]+']'+t[b:]
        print(f'{i}{t}',end='|')
if __name__=='__main__':shortlist()
