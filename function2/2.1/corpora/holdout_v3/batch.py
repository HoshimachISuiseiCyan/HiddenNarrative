"""Create a reproducible annotation order, with per-thread and per-spelling caps."""
from sample import *
def batches():
    src=read(ROOT/'queues.json')
    selected={}
    for split in ['dev','test']:
        dev=split=='dev'
        for name in ('base','more','social','multi','plain','roles','originalCOLD','originalSCCD','other'):
            k=split+'_'+name
            rows=[]
            visits=Counter()
            counts=Counter()
            for r in src[k]:
                t=r['text']
                codes=terms(t)
                group=r['upstream'].get('thread') or r['upstream'].get('session')
                if group and visits[group]>=(5 if dev else 3):continue
                if name=='base':
                    if len(t)>(21 if dev else 25):continue
                    limit=(74 if dev else 46) if codes[0] in ('fw','nt') else (34 if dev else 20)
                if name=='more':
                    if len(t)>22 or codes[0] not in ('xxn','cs','bb','cjb','byd','bt','sz','sm','xxs','sj','xjb','mb','ry'):continue
                    limit=(25 if dev else 13) if codes[0] in ('xxn','cs','byd','bb') else (8 if dev else 4)
                if name=='plain':
                    if len(t)>19 or codes[0] in ('md','tm','cn'):continue
                    limit=5 if dev else 2
                if name=='multi':
                    if len(t)>24 or len(codes)!=2:continue
                    limit=16 if dev else 8
                if name.startswith('original'):
                    if len(t)>112:continue
                    limit=10 if dev else 6
                if name in ('social','roles','other'):
                    if len(t)>63:continue
                    limit=20 if dev else 10
                if counts[codes[0]]>=limit:continue
                rows.append(r)
                counts[codes[0]]+=1
                if group:visits[group]+=1
            selected[k]=rows
    # Sample mentions, homographs, self-descriptions and denials without consulting predictions.
    used={r['uid'] for rows in selected.values() for r in rows}
    for split in ['dev','test']:
        extra=[]
        threads=Counter()
        forms=Counter()
        for category in ('base','more','multi'):
            for r in src[split+'_'+category]:
                if r['uid'] in used:continue
                t=r['text']
                if not re.search(r'我(真|就|也|们|才|也真|就是|还)?是|我这种|我这[个种]|自[己称]|什么意|什么梗|是啥|啥意|啥梗|为啥叫|怎么叫|怎么就|缩写|不能骂|别骂|意思是|不许骂|为什么叫|怎么骂|别叫|不许叫|叫我|别说|为什么要骂|是指|全称|是什么|怎么读|是骂|怎么说|不会真|玩家|打[ ]?[Cc][Ss]|玩[ ]?[Cc][Ss]|[Cc][Ss][2]|比亚迪|型号|字母|[Rr][Zz]吧|骂我|骂他|骂人|[Bb][Yy][Dd].{0,6}[车款]|[Ss][Bb]的意思',t):continue
                g=r['upstream']['thread']
                code=terms(t)[0]
                if threads[g]>=2 or forms[code]>=(18 if split=='dev' else 8):continue
                extra.append(r)
                threads[g]+=1;forms[code]+=1
        selected[split+'_context']=extra
    return selected
if __name__=='__main__':
    for k,q in batches().items():print(k,len(q),Counter(terms(r['text'])[0] for r in q).most_common(8))
