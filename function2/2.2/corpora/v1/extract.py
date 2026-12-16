"""只为离线标注排队。词形初筛不进入应用，也不直接决定参考标签。"""
import re,json,zstandard,hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fetch import HERE,TEMP,digest
from pathlib import Path

FIND=re.compile(
 r'[莎沙纱傻啥鲨煞厦杀撒洒砂痧儍刹煋][逼必哔比币毕壁笔批碧皮鼻臂匹匕弊闭毙屄杯饼呗痹璧嘚贝布蔽狗雕吊掉篮篮蓝卵叉瘪毖杯狍]'
 r'|[脑闹恼瑙老铑捞孬劳][瘫滩摊贪坛谭痰残馋蚕餐灿惨参粲毯弹缠铲瘫瘫]|[垃拉辣腊蜡啦喇剌][圾鸡几基姬寄机极吉集及绩脊]'
 r'|[非肥匪沸废费飞肺菲斐吠][舞武雾务物五无屋勿午巫吴坞悟]|[弱若偌箬蒻][智治至志质制只纸鸡寄支障汁知]'
 r'|[畜初出楚除处触促粗][生牲升声笙笋身]|[贱健剑见建箭键舰鉴间渐][人仁银货获种婢逼逼骨狗女人民]|[婊表裱彪标镖][子字紫砸仔孜纸人杂]'
 r'|[杂砸咋扎][种钟中总仲碎粹岁]|[白百拜摆][吃痴迟驰池瓷持齿]|[智志制致知只][障杖仗账胀章帐障胀]'
 r'|[蠢纯春唇醇][猪朱珠诸货获比逼笔狗材才蛋驴]|[笨本苯][蛋但淡旦丹比逼笔狗猪]|[狗勾苟够构钩沟][东西东东比逼币笔屎史食托腿杂日叫崽儿娘屁仔货种奴]'
 r'|[死四似伺司寺肆思私斯撕屎史][妈麻马吗玛嘛抹🐴母全家去吧爹跌碟]|[尼倪拟泥妮你妳伱他她它恁里][妈嘛马玛麻吗吗抹蚂🐴爹爸]'
 r'|[草曹操艹槽糙超炒焯抄肏][你尼泥拟妮倪妳大他她它恁家吗妈马]|[滚衮棍混滚][蛋淡旦丹犊出粗开吧]|[去区曲][死四似寺屎史世势]'
 r'|[神深申肾伸][金经精井晶京径景筋禁茎]|[睿瑞锐弱弱][智致至治制志只知纸]|[脑恼瑙][子籽纸梓紫]|[牛纽扭][马吗妈麻玛]'
 r'|[母木幕慕牡沐暮牧][狗沟勾苟猪朱珠诸人刃仁畜主够]|[小晓笑][丑仇臭畜出生]|[扑仆铺普][街该盖阶]|[可克][怜莲脸]'
 r'|[坏怀淮][种钟中]|[龟归闺规硅][孙损荪儿男南楠头]|[舔田填添甜掭][狗勾苟]|[屎史矢始][壳克坑尿一样]|[屁皮批][话化画眼燕宴]'
 r'|[二而儿尔][货祸获活笔比逼臂百]|[废费飞][柴财才材]|[孤古鼓骨][儿尔而]|[死四似][肥非宅飞废]'
 r'|[沙傻煞纱杀][子籽仔纸紫]|[残餐蚕][废费飞疾级鸡]|[滚衮混][远元原]|[破泼][鞋协邪斜]|[汉汗旱][奸尖煎坚间]'
 r'|[奶乃奈][奶乃]|[大带呆][便变粪奋纱撒傻啥沙煞]|[哈蛤][批皮啤比逼币]|[脑恼瑙][瘤流]|[出生牲][口畜物]'
 r'|[臭丑][逼比笔币批狗苟虫冲脸莲傻沙婊表]|[脑捞老恼][谈郯]|[司似四死][了啦勒][妈吗马嘛麻]|[摆白][烂兰]|[猪朱珠][脑头狗哥鼻比逼]'
 r'|[鬼龟归][子籽纸紫]|[老捞][鼠树比逼登灯邓凳狗苟勾畜]|[人仁银][渣扎查咋乍眨]|[亖屎史似司][了吧去全马妈爹麻完掉个远]'
 r'|[黑嘿嗨][鬼龟贵跪奴怒蛆区曲猪]|[王汪亡][八吧巴拔]|[勾够狗苟][罕汉汗]|[傻逼弱智蠢废贱狗死妈脑傻你泥尼].{0,2}[币毕玛骂码杖胀皮馋餐皿麻嘛亖]'
)
DIRECT=re.compile('垃圾|蠢货|废物|傻逼|傻子|傻狗|脑残|神经病|脑瘫|畜生|畜牲|弱智|杂种|狗东西|白痴|贱人|智障|人渣|蠢猪|贱货|骗子|蠢蛋|笨蛋|混蛋|蠢驴|去死|狗屎|滚蛋|不要脸|有病|王八蛋')
DROP=re.compile(r'回.{0,2}复.*[:：]|^回复|^回覆|https?[:/]|www\.|@|＠|\d{6}|贴吧用户|加群|群号|私信|微信号|QQ号|[<>]|(\S)\1{6,}|[\x00-\x1f\u200b-\u200f\u2028\u2029�]',re.I)
REPLY=re.compile(r'^(?:回复\s*)?[@＠][^:：]{1,50}[:：]\s*')
def clean(t):
    return 4<=len(t)<=100 and t.isprintable() and not DROP.search(t) and len(re.findall('[一-鿿]',t))>=4

def scan(i):
    prefix='post-' if i>=9 else ''
    number=i-9 if i>=9 else i
    name=f'{prefix}part-{number:05}.jsonl.zst'
    path=TEMP/name
    assert digest(path)==json.loads((HERE/'sources.json').read_text('utf8'))[name]['sha256']
    out=HERE/'extracted'/f'part-{i}.jsonl'
    freq=Counter()
    if i<9 and out.exists() and (HERE/'extracted.json').exists():
        row=json.loads((HERE/'extracted.json').read_text(encoding='utf8'))[i]
        if digest(out)==row['sha256']:return row
    with zstandard.open(path,'rt',encoding='utf8') as stream,out.open('w',encoding='utf8',newline='\n') as f:
        for j,line in enumerate(stream):
            r=json.loads(line)
            t=REPLY.sub('',r['text']).strip()
            if len(t)<4 or len(t)>100:continue
            found=FIND.search(t)
            if not found and not (j%6==0 and DIRECT.search(t)) and j%71:continue
            if not clean(t):continue
            thread=hashlib.sha256(str(r['tid']).encode()).hexdigest()[:16]
            freq[found[0] if found else '-']+=1
            f.write(json.dumps([j,thread,t],ensure_ascii=False)+'\n')
    print(i,j+1,sum(freq.values()),freq.most_common(12),flush=True)
    return dict(lines=j+1,kept=sum(freq.values()),sha256=digest(out))
if __name__=='__main__':
    (HERE/'extracted').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as workers:
        data=list(workers.map(scan,range(17)))
    (HERE/'extracted.json').write_text(json.dumps(data,indent=2),encoding='utf8')
