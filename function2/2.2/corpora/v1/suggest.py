"""2.2 数据整理专用的候选与来源隔离。应用推理和训练均不导入本模块。"""
import sys,csv,re,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from extract import HERE, clean, DROP, DIRECT, FIND
from fetch import ROOT,SRC,digest
sys.path.insert(0,str(ROOT))
from spans.model import text_key
from phonetics import compare

PROJECT=ROOT.parents[1]
# 围绕原语料中出现的写法给标注员建议。原写和谐音必须有变化。
FAMILIES={
"傻逼":"[傻沙莎煞杀纱砂鲨啥刹撒洒厦痧儍煞沙鲨煞][逼比笔币必毕毙闭哔壁碧臂皮批匹鼻蔽弊匕鄙璧痹嗶敝陛俾彼]",
"废物":"[飞肥沸匪菲非斐肺费废吠][物舞务雾无五屋武午巫吴勿悟伍坞吾侮]",
"脑残":"[脑恼闹瑙孬老捞][残蚕餐惨灿馋缠参粲铲]",
"脑瘫":"[脑恼闹瑙孬老捞][摊瘫滩贪谈坛谭痰毯弹探叹郯]",
"弱智":"[若弱偌蒻箬][智致至制治质志只纸知指值汁支芝置植]",
"垃圾":"[辣垃拉啦腊蜡喇剌][圾基机几寄鸡吉姬极集及绩脊]",
"畜生":"[初出畜楚触处除][生牲升声笙]",
"蠢猪":"[纯蠢唇春醇][猪朱珠诸主]",
"蠢货":"[蠢纯春唇][货获祸霍惑]",
"蠢逼":"[唇纯蠢春][笔逼币臂比]",
"笨逼":"[本笨苯][比逼笔币]",
"笨蛋":"[本笨苯][旦但蛋淡丹]",
"二逼":"[二儿尔而][比笔币逼臂哔]",
"二货":"[二儿尔而][货获祸]",
"婊子":"[婊表标裱彪镖][子纸字仔籽紫]",
"贱人":"[剑贱见健键鉴舰建箭间][人仁]",
"贱种":"[剑键贱建健][种冢钟]",
"智障":"[智制志只知致][障杖仗帐账胀]",
"杂种":"[杂咋砸扎][种钟中总仲]",
"白痴":"[白摆百][吃驰痴迟齿池]",
"母狗":"[母慕木沐幕牧牡暮][狗勾苟沟够]",
"母猪":"[母慕木沐幕牧牡暮][猪朱珠主诸]",
"母人":"幕刃|慕人|沐人",
"狗屎":"[狗苟勾构够][史屎使矢]",
"狗叫":"[勾苟够]叫",
"神经病":"神精病|神经冰|神金病|神经饼|神经并",
"神经":"神金|神精",
"傻狗":"[沙杀纱莎啥傻][狗勾苟够沟]",
"狗东西":"[勾苟够]东西|狗东[西熙吸希]",
"舔狗":"[田填添舔甜][勾狗苟]",
"人渣":"[人仁][查扎眨渣]",
"傻子":"[傻沙纱莎][纸籽紫仔]",
"滚蛋":"[滚棍衮][蛋淡旦丹]",
"龟男":"[龟归闺硅规][男南楠]",
"孤儿":"[古孤鼓骨][儿尔而]",
"黑鬼":"[黑嘿嗨][鬼龟贵跪]",
"死妈":"[死似思斯四司私丝亖][妈马麻玛吗嘛]",
"死全家":"[似思斯四司私丝亖]全家",
"去死":"去[似思斯四司私屎史亖寺]",
"你妈":"[你尼泥拟倪妮][妈麻马玛码]",
"操你妈":"[操草炒曹槽肏超糙][你尼泥拟倪妮][妈麻马玛码吗嘛]",
"你妈死了":"[你尼泥][妈麻马码玛吗][似思四死司亖私屎]了",
}
AMBIG={'白吃','表子','表字','彪子','见人','建人','生口','初升','出生','初生','出声','处生','沙皮','啥比','啥必','啥逼','啥皮','啥批','啥狗','啥币','啥笔','射手','儿比','二比','王吧','死马','司马','死吗','你麻','泥马','尼玛','你马','尼马','你码','你玛','似吗','思吗','四吗','神金','神精','制杖','飞屋','狗比','田狗','古尔','辣鸡','勾史','飞舞','木人','间人','杀狗','拉机','拉几','古儿','司吗','史吗','本比','若只','笔记','母主','老坛','唇珠','母猪','老谭','若知','而比','施主','老残','杀币','撒币','傻子','脑残','黑龟'}
EXCLUDE=re.compile('不许|不要叫|别叫|叫我|[他说你]骂|骂我|骂人|骂他|骂你|骂的|骂她|不骂|骂了|别骂|[“”「」『』‘’"【】]|这个词|这个字|翻译|拼音|谐音|意味着|意思是|什么意思|什么梗|你说我|我成|我是|我就是|我也|我是个|我这种|我就像|我自己|我这个|我们|我才是|自称|自嘲|自认|我真|我像|骂成|骂过|把我|是我|吧主|吧友|弱智吧|若.吧|这个吧|那个吧|..吧打过来|若.⑧|若.8|若.八|吧里|[吧巴]发|《|》|视频|广告|帖子|动漫|剧情|小说|歌词|电影|游戏|策划|公司|店家|快递|软件|装备|衣服|首歌|这首|手机|产品|这车|食物|鸡翅|鸡肉|鸡腿|这菜|天气|技能|道具|机制|音乐|电脑|段子|教程|梗图|笑话')
TARGET=re.compile(r'你|他|她|它们|这[些种个帮群俩两仨只位]|那[些种个帮群俩两仨只位]|楼上|楼下|楼主|层主|[男女]的|绿牌|蓝牌|黄牌|粉丝|小编|博主|有个|还有个|都是|是[个只群]|一[个群帮堆只]|哪来|[这那有]人|人均|属于是|人家|确实是|真是|纯纯|[小老大]子|[这那]货|[这那]位|[这那]俩|建议|这货|发言|这群人|什么人|[lL][zZ]|[uU][pP]主|评论区|底下|别洗|别装|[男女]人|[男女]生|[你他她]们|赶紧|闭嘴|滚|[一二三四五六七八九十]楼|[一二三]位|[老大]哥|[孙儿]子|畜生|玩意|东西|脑子|没脑|低能|[谁哪]家的')
CLUE=re.compile('是[个只群]?|[这那哪一][个种些只群俩帮]|一[帮群堆]|纯纯[的]?|纯|[这那]|[老小大]|[你他她]们?|真|人均|楼主|楼上|层主|[lL][zZ]|全是|[真挺]的|[一二两]个|看[这那]|典型的')
EXTRA=re.compile(r'纱布|沙雕|傻雕|煞雕|傻掉|沙掉|傻呗|啥呗|沙贝|沙杯|傻杯|啥杯|撒贝|哈皮|哈批|憨批|死了?🐴|亖|你🐴|似了|司了|史了|勾罕|[你尼泥]吗[的死]|你嘛的|你妈[比币笔逼]|[踏塔他]马的|[你泥尼]麻痹|小丑东西')
GROUPED=re.compile('|'.join(f'(?P<G{i}>{v})' for i,v in sorted(enumerate(FAMILIES.values()),key=lambda kv:-len(list(FAMILIES)[kv[0]]))))
REGEX=re.compile("|".join(FAMILIES[k] for k in sorted(FAMILIES,key=lambda s:-len(s))))
def marks(t):
    out=[]
    for m in REGEX.finditer(t):
        raw=m[0]
        orig=list(FAMILIES)[int(GROUPED.fullmatch(raw).lastgroup[1:])]
        if orig==raw or raw=='畜牲' or raw=='傻逼':continue
        if raw=='建人' and t[:m.start()].endswith('福'):continue
        if raw=='思吗' and t[:m.start()].endswith('意'):continue
        if raw=='你马' and t[m.end():].startswith('上'):continue
        if raw=='你麻' and t[m.end():].startswith('烦'):continue
        if raw=='你码' and t[m.end():].startswith('的'):continue
        if raw=='出声' or raw=='初升' or raw=='表字':continue
        out.append((m.start(),m.end(),orig))
    return out
def norm(t):
    return ''.join(c for c in text_key(t.replace("USERNAME","某人")) if c.isalnum())
def hashed(t):
    return hashlib.sha256(t.encode()).hexdigest()
def key(t):
    return hashed(text_key(t))
def stable(t):
    return re.sub(r'(.)\1{2,}',r'\1\1',norm(t))
def template(t):
    return re.sub(r'\d+','0',stable(REGEX.sub('变',t)))
def read(p):
    return json.loads(Path(p).read_text('utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def lines(p):
    with Path(p).open(encoding='utf-8-sig') as f:
        for l in f:
            if l.strip():yield json.loads(l)
def save(p,items):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf8',newline='\n') as f:
        for item in items:f.write(json.dumps(item,ensure_ascii=False,separators=(',',':'))+'\n')
def snapshot():
    """老项目所有分区都按同文回避。保留哈希，绝不读取用户复核数据库。"""
    texts,groups,threads,tpl=set(),set(),set(),set()
    def add(t):
        if t:
            texts.add(hashed(stable(t)))
            groups.add(key(t))
            if len(pt:=template(t))>=6:tpl.add(hashed(pt))
    for base in [PROJECT/'function1/data',PROJECT/'function2/2.1/data']:
        for split in ['train','dev','test','unlabeled','weak']:
            for f in (base/split).glob('*.jsonl'):
                for row in lines(f):
                    add(row['text']);add(row.get('original'))
                    if row.get('family'):groups.add(row['family'])
                    if tid:=row.get('upstream',{}).get('thread'):threads.add(tid)
    for fn in range(2,6):
        for split in ['train','dev','test','unlabeled']:
            p=PROJECT/f'function{fn}/data/{split}.csv'
            if not p.exists():continue
            for row in rows(p):
                add(row.get('text'));add(row.get('original'))
    for row in read(SRC/'pcr.json'):add(row['text'])
    for row in read(SRC/'pcr.json'):groups.add(key(row['text']))
    frozen={k:sorted(v) for k,v in dict(texts=texts,groups=groups,threads=threads,templates=tpl).items()}
    (HERE/'reserved.json').write_text(json.dumps(frozen, separators=(',',':')),encoding='utf8')
    print({k:len(v) for k,v in frozen.items()})
def forums():
    for i in range(17):
        for j,g,t in lines(HERE/f'extracted/part-{i}.jsonl'):
            yield f'{"C" if i<9 else "P"}{i if i<9 else i-9}-{j}',g,t
def weibo():
    for part in ('media','supplyment'):
        for n,l in enumerate((SRC/f'weibo_{part}.txt').read_text('utf-8-sig').splitlines()):
            fields=l.split('\t')
            if len(fields)<5 or n==0:continue
            t=fields[1].strip().replace('USERNAME','某人')
            if clean(t):yield f'W{part[0]}-{n}',t,''.join(fields[2:5])
def acceptable(t,ms,strict):
    if not ms or EXCLUDE.search(t) or EXTRA.search(t):return False
    if not TARGET.search(t) and (strict or not re.search('玩意|东西|一个|一个人|脑子|鉴定|滚|纯|蠢|一样|真|一条|一只|大|这种|这么|弱智|多少|哪来|[啊了是吗呢]',t)):return False
    for a,b,y in ms:
        x=t[a:b]
        if not compare(x,y)[0]:return False
        if y in ('你妈','死妈','操你妈','你妈死了','去死','死全家'):
            if y=='你妈' and not re.search(r'你[马麻玛码][死似四没先炸飞走的个逼了爆缝啥]|[草操去日干看说笑玩吃给爬滚][你尼泥][麻玛码马]|[你尼泥][马麻玛码][的比逼]',t):return False
            if y=='死妈' and re.search('司马[懿迁光昭师炎氏相家南王衷错]|诸葛|魏国|三国|项羽|历史|[意好]思吗|[累笑气吓饿]死吗|[想会要]死吗|战马',t):return False
            if y=='去死' and not re.search('你|赶紧|建议|怎么不|快点|能不能|不如|怎么还不|都去|快去',t):return False
            continue
        if x in AMBIG:
            left=t[max(0,a-7):a]
            right=t[b:b+8]
            if not (re.search('这[些种个群帮只俩]?|那[个种群只]?|[一几两每][个群只堆]|是个?|[你他她]|楼主|[lL][zZ]|纯纯的?|大|小|真|老|[你他她]们|都是|[男女]的|[哪这那]来的?|群|层主',left) or re.match('东西|玩意|一个|一样|滚|闭嘴|[你他她]|发言|[们啊吧]|别叫',right)):return False
            if x in ('出生','初生','处生') and re.search('出生[的于地在就到前后率证日期时]|[没才刚从人一早晚未生年月日代前后要]出生|[我你他她]出生|初生[牛儿婴]|生孩|年|父母|爸妈|选择出生|哪[里儿]出生|时间|年代|户口|国籍|小孩|孩子',t):return False
            if x in ('啥比','啥必','啥逼','啥批','啥皮') and re.match('赛|例|要|较|喻|如|划|方|试|我|你|他|她|这|那|不|得|须|拼|起|武|值|分|率',right):return False
            if x in ('飞舞','飞屋') and re.search('蝶|飞舞的|跳舞|雪|飞屋环游|花|空中|翅|飞行|天空|飘舞|满天|风中|漫天|随风|漫舞|随之|音符|柳絮|到处|树叶|烟花',t):return False
            if x in ('见人','建人','表字','初升','间人','出声','田狗','儿比','白吃','古尔','木人','表子','老坛','老谭','神金','神精','唇珠','而比','老残','撒币','皮肤','司吗'):return False
    return True
if __name__=='__main__':snapshot()
