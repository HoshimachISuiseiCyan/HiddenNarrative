"""从训练片段学习读音对应关系和上下文分类。推理只接收正文与已拟合参数。"""
from collections import Counter, defaultdict
from functools import lru_cache
import re

from phonetics import compare as align, readings, distance

compare = lru_cache(maxsize=32768)(align)
from spans.model import HAN, text_key

WEIGHTS = (.05, .2, .5)
CLAUSE = re.compile(r'[,，。；;？！?!\n]')


@lru_cache(maxsize=65536)
def compatible(x, y):
    return x == y or any(distance(u, v) < 3 for u in readings(x) for v in readings(y))


def index(rows):
    # 还原目标从本轮采用的训练片段提取。未给出还原的人工片段仍参与拟合。
    targets = Counter()
    forms = defaultdict(Counter)
    observed = set()
    sizes = set()
    for row in rows:
        for a, b in row["spans"]:
            raw = row["text"][a:b]
            y = row.get("expansions", {}).get(raw)
            observed.add(raw)
            sizes.add(b-a)
            if y and compare(raw, y)[0]:
                forms[raw][y] += row["weight"]
                targets[y] += row["weight"]
    by_first = defaultdict(list)
    for y in targets:
        by_first[y[0]].append(y)
    return dict(targets=targets, forms=dict(forms), observed=observed,
                first=dict(by_first), sizes=sorted(sizes))


@lru_cache(maxsize=65536)
def initials(c, starts):
    return tuple(x for x in starts if compatible(c, x))


def alternatives(raw, idx):
    if raw in idx['targets']:
        return ()  # 已学到的原写本身不作为谐音变体
    if raw in idx["forms"]:
        return (idx["forms"][raw].most_common(1)[0][0],)
    possible = []
    for x in initials(raw[0], tuple(idx["first"])):
        for y in idx["first"][x]:
            if len(y) != len(raw) or not all(compatible(u,v) for u,v in zip(raw[1:],y[1:])):
                continue
            ok, relation, _ = compare(raw, y)
            if ok:
                possible.append((relation != "近音", sum(u==v for u,v in zip(raw,y)), idx["targets"][y], y))
    if possible:
        return (max(possible)[-1],)
    if raw in idx['observed']:
        return (None,)
    return ()


def candidates(text, idx, memo=None):
    if memo is None:
        memo = {}
    for m in HAN.finditer(text):
        for a in range(m.start(),m.end()):
            for size in idx["sizes"]:
                b = a + size
                if b > m.end():
                    break
                raw = text[a:b]
                if raw not in memo:
                    memo[raw] = alternatives(raw,idx)
                for y in memo[raw]:
                    yield a,b,y


def features(text, a, b, y):
    # 不加入数据来源、样本编号或分区。遮去候选，学习前后文是否像在贬损人。
    raw = text[a:b]
    left, right = text[:a], text[b:]
    prev, after = CLAUSE.split(left)[-1], CLAUSE.split(right)[0]
    c = {"词/"+raw:1.0, "首/"+raw[0]:.65, "尾/"+raw[-1]:.65,
         "音组/"+(y or raw):.55, "长度/"+str(len(raw)):.3}
    if y:
        c["相近/"+compare(raw,y)[1]] = .5
        c["相同字数/"+str(sum(u==v for u,v in zip(raw,y)))] = .45
    for side, ctx in (("左",prev[::-1]), ("右",after)):
        x = ctx.strip().casefold()
        c[side+"边界/"+str(not x)] = .65
        for n in (1,2,3):
            if len(x)>=n:
                c[side+"邻/"+x[:n]] = 1.2
        for n in (1,2):
            for i in range(min(len(x)-n+1, 8)):
                c[side+"境/"+x[i:i+n]] = .75 if n==1 else .55
    c["两侧/"+left[-1:]+"_"+right[:1]] = .8
    for ch in left[-14:]+right[:14]:
        if not ch.isspace():
            c["上下文/"+ch] = .45
    return c


def examples(rows,idx):
    memo = {}
    examples = []
    negative = Counter()
    for i,row in enumerate(rows):
        t = row["text"]
        gold = set(map(tuple,row["spans"]))
        found = {(a,b):y for a,b,y in candidates(t,idx,memo)}
        if not found:
            # 让没有谐音候选的帖子以少量随机背景片段参与上下文学习。
            segments = [m for m in HAN.finditer(t) if len(m[0])>=2]
            if not segments:continue
            m = max(segments,key=lambda x:len(x[0]))
            start = m.start() + i % (len(m[0])-1)
            found[start,start+2] = None
        for (a,b),y in found.items():
            hit = (a,b) in gold
            if y and not hit:
                negative[t[a:b]] += 1
            scale = 1. if hit or y is not None else .04
            examples.append((features(t,a,b,y), hit, scale, row["weight"] < 1.))
    idx['ambiguous'] = {k for k,n in negative.items() if n>=2}
    return examples


def fit_context(training, weight):
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction import DictVectorizer
    mapper = DictVectorizer()
    matrix = mapper.fit_transform([r[0] for r in training])
    clf = LogisticRegression(solver="liblinear", C=1.3, random_state=22, max_iter=250)
    clf.fit(matrix, [int(r[1]) for r in training],
            sample_weight=[scale*(weight if weak else 1.) for _,_,scale,weak in training])
    return dict(mapper=mapper,clf=clf)


def predict_context(head, texts, coords):
    if not coords:return []
    data = [features(texts[i],a,b,y) for i,a,b,y in coords]
    mat = head["mapper"].transform(data)
    return list(map(float,head["clf"].predict_proba(mat)[:,1]))


def describe(texts, idx):
    memo = {}
    return [(i,a,b,y) for i,t in enumerate(texts) for a,b,y in candidates(t,idx,memo)]


# 只在可能有歧义时请本地模型独立阅读。词表里没有人工编写的攻击项。
DISCOURSE = re.compile(r'说我|骂我|别[叫说骂喊]|不要|不该|请勿|不是|并非|没说|否认|被[人他她]?骂|'
                        r'意思|用词|这个词|我[真就]?是|自嘲|自称|引用|[《》“”‘’「」"]')


def read_context(text,a,b,y,p,idx):
    from context_check import context_choice
    if not text_key(text[:a]+text[b:]):
        return "孤立词"
    if y is None:
        return "缺少还原"
    # 句内明确制止或转述只作用到当前提及，不能抹去下一句的回骂。
    left = CLAUSE.split(text[max(0,a-24):a])[-1].rstrip("“‘「『\" ")
    if re.search(r"(?:不要|别|禁止|请勿|不准|不能)(?:再|随便)?(?:叫|喊|称|骂|说|用)(?:人家|他人|别人|对方|[你我他她]们?)?(?:[是为作]|是个|是一个)?$|(?:被人|有人|别人|他|她)(?:叫|喊|骂|说)我(?:是个|是)?$",left):
        return "转述"
    if p < .16:
        return "低分"
    if (.28 <= p <= .67 or text[a:b] in idx["ambiguous"]
            or DISCOURSE.search(text[max(0,a-18):b+12]) or text.count(text[a:b])>1):
        return context_choice(text,a,b)
    return "未调用"


def combine(p, choice, alpha):
    if choice in ("孤立词","缺少还原"):
        return None
    if choice == "转述":
        return .10*p
    if choice in ("骂人","普通","存疑"):
        q = {"骂人":1., "普通":0., "存疑":.5}[choice]
        return (1-alpha)*p + alpha*q
    return p


def resolve(items,cut):
    # 一次性按分数去掉互相覆盖的解释，保留不同位置的重复出现。
    hits = []
    for k,(a,b,s) in sorted(enumerate(items),key=lambda e:(
            -(e[1][2] if e[1][2] is not None else -1.),e[1][0]-e[1][1],e[1][0])):
        if s is None or s<cut:continue
        if not any(a<items[j][1] and b>items[j][0] for j in hits):
            hits.append(k)
    return set(hits)


def performance(groups, gold, cut):
    matched = proposed = tp = positives = 0
    for i,items in groups.items():
        hits = resolve(items,cut)
        if hits:
            positives += 1
            tp += bool(gold[i])
            proposed += len(hits)
            matched += sum(items[k][:2] in gold[i] for k in hits)
    post_f1=2*tp/max(1,positives+sum(map(bool,gold)))
    span_f1=2*matched/max(1,proposed+sum(map(len,gold)))
    return dict(post_f1=post_f1,span_f1=span_f1,precision=tp/max(1,positives),
                recall=tp/max(1,sum(map(bool,gold))),cut=cut)


def select(dev, coords, scores, choices, alphas):
    gold = [set(map(tuple,r["spans"])) for r in dev]
    runs = []
    for alpha in alphas:
        groups = defaultdict(list)
        for (i,a,b,y),p,q in zip(coords,scores,choices,strict=True):
            groups[i].append((a,b,combine(p,q,alpha)))
        for threshold in range(30,76,2):
            runs.append(dict(performance(groups,gold,threshold/100),alpha=alpha))
    # 同时约束整帖与边界表现；同分时优先精确率。
    return max(runs,key=lambda r:(r["span_f1"]+r["post_f1"],r["precision"],r["cut"]))


def train(rows,dev,progress=None):
    idx = index(rows)
    training = examples(rows,idx)
    if progress:progress(25,"学习片段和语境，比较弱标签权重")
    texts = [r["text"] for r in dev]
    coords = describe(texts,idx)
    candidates_by_weight = []
    variants = WEIGHTS if any(r["weight"]<1 for r in rows) else (1.,)
    # 先在验证集上比较上下文分类器，之后只对最好的分类器校准联合判定。
    for weight in variants:
        head = fit_context(training,weight)
        scores = predict_context(head,texts,coords)
        metrics = select(dev,coords,scores,["未调用"]*len(coords),[0.])
        candidates_by_weight.append((dict(metrics,weight=weight),head,scores))
    selected,head,scores = max(candidates_by_weight,
        key=lambda v:(v[0]["post_f1"]+v[0]["span_f1"],v[0]["precision"]))
    if not selected["span_f1"]:
        raise ValueError("验证集上未找回正确位置，请补充训练片段。")
    checks = []
    for k,((i,a,b,y),score) in enumerate(zip(coords,scores,strict=True)):
        if progress and k%10==0:
            progress(35+int(42*k/len(coords)),f"验证集 · 判别歧义片段 {k+1}/{len(coords)}")
        checks.append(read_context(texts[i],a,b,y,score,idx))
    best = select(dev,coords,scores,checks,[.15,.25,.35,.45,.55])
    head.update(index=idx,selected=best,weak_weight=selected["weight"],
                comparison=[c[0] for c in candidates_by_weight],policy="context-v2")
    return head,len(training),best["cut"],best["span_f1"]


def score_text(text,head):
    coords = describe([text],head["index"])
    scores = predict_context(head,[text],coords)
    return [(a,b,y,s) for (_,a,b,y),s in zip(coords,scores,strict=True)]


def inspect(text,head):
    idx = head["index"]
    rule = head["selected"]
    cut = rule["cut"]
    details, items = [], []
    for a,b,y,p in score_text(text,head):
        raw = text[a:b]
        choice = read_context(text,a,b,y,p,idx)
        score = combine(p,choice,rule["alpha"])
        if y:
            ok,relation,reading = compare(raw,y)
            if not ok:continue
        else:
            relation,reading = "待核对","训练只标出了位置"
        if choice=="低分" and p<.05:
            continue
        items.append((a,b,score))
        details.append({"原词":raw,"还原":y or "待核对","位置":f"[{a}, {b})",
            "读音关系":relation,"变化字读音":reading,"作者用法":choice,
            "训练分":p,"片段分":score,"span":[a,b],"复核":choice,
            "核对":f"语境分类 {p:.3f} · 本地复核 {choice} · 门槛 {cut:.2f}"})
    selected=resolve(items,cut)
    spans=[]
    for i,row in enumerate(details):
        score=row["片段分"]
        if i in selected:
            spans.append(row["span"])
            row.update(判断="命中",作者用法="攻击")
        elif score is not None and score>=cut:
            row.update(判断="未检出",作者用法="重叠候选")
        elif score is None or score>=max(.15,cut-.12):
            row.update(判断="待复核",作者用法="存疑")
        else:
            row.update(判断="未检出",作者用法="引用" if row["复核"]=="转述" else "正常")
    vote=1 if spans else -1 if any(q["判断"]=="待复核" for q in details) else 0
    return dict(vote=vote,fusion_vote=1 if vote==1 else -1,spans=spans,
                score=max((s for a,b,s in items if s is not None),default=None),
                details=details,rejected=[])
