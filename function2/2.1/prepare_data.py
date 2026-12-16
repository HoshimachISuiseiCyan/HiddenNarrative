"""生成独立的 2.1 材料。运行时无需访问原项目。重建时仅用冻结的语料快照。"""
import csv
import json
import re
import random
from collections import defaultdict, Counter
from pathlib import Path
from hashlib import sha256
from pypinyin import lazy_pinyin, Style
from spans.model import DATA, candidates, initials, text_key, check_sets

C = DATA.parent/"corpora"
def read(p):
    return json.loads((C/p).read_text(encoding="utf-8-sig"))
def save(path, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
def key(s):
    return sha256(text_key(s).encode()).hexdigest()
def py(term):
    return "".join(lazy_pinyin(term,style=Style.FIRST_LETTER))

def snapshot(root):
    """一次性摘取本地公开语料的相关字段，不拷贝数据库和用户修正。"""
    blocked = set()
    for s in ("dev","test"):
        for r in csv.DictReader((root/f"function2/data/{s}.csv").open(encoding="utf-8-sig")):
            blocked.update(key(r[k]) for k in ("text","original"))
        for r in csv.DictReader((root/f"数据集/COLDataset-main/COLDataset/{s}.csv").open(encoding="utf-8-sig")):
            blocked.add(key(r["TEXT"]))
    for file in (root/"function1/data/test").glob("*.jsonl"):
        blocked.update(key(json.loads(line)["text"]) for line in file.read_text(encoding="utf-8-sig").splitlines() if line)
    save(C/"reserved.jsonl", sorted(blocked))
    refs = []
    for file in sorted((root/"function1/data/train").glob("*.jsonl")):
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            if line:
                r=json.loads(line)
                if r["spans"] and key(r["text"]) not in blocked:
                    refs.append(r)
    save(C/"origin_spans.jsonl",refs)
    rows=[]
    for kind,filename,field in [("COLD","COLDataset-main/COLDataset/train.csv","TEXT"),
                                 ("SWSR","SWSR/SexComment.csv","comment_text"),
                                 ("CDial","CDial-Bias-main/train.csv","a")]:
        for i,r in enumerate(csv.DictReader((root/"数据集"/filename).open(encoding="utf-8-sig"))):
            t=r[field]
            if t and key(t) not in blocked and len(t)<=180 and candidates(t) and not re.search(r"(?i)https?[:/]|[0-9]{7}|@[^\s]+|USERNAME",t):
                rows.append(dict(id=f"{kind}-{i}",text=t,source=kind,neutral=kind=="COLD" and r["label"]=="0"))
    save(C/"community.jsonl",rows)

def lines(name):
    return [json.loads(x) for x in (C/name).read_text(encoding="utf8").splitlines() if x.strip()]

def make():
    rng=random.Random(2101)
    reserved=set(lines("reserved.jsonl"))
    sets=defaultdict(list)
    seen=set()
    families={}
    skipped=Counter()
    def put(split,uid,t,src,spans=None,original="",reason="",truth=None):
        group="train" if split in ("weak","pool") else split
        h, fam=key(t),key(original or t)
        if h in seen or (group=="train" and (fam in reserved or h in reserved)) or any(families.get(k,group)!=group for k in (h,fam)):
            skipped[split]+=1
            return
        if not text_key(t) or any(tuple(p) not in candidates(t) for p in spans or []):
            raise ValueError((uid,t,spans))
        seen.add(h)
        families[h]=families[fam]=group
        row=dict(id=uid,text=t,source=src,family=fam)
        if split in ("weak","pool"):
            sets["unlabeled"].append(row.copy())
        if split!="pool":
            row.update(spans=spans)
            if original:
                row.update(original=original)
            if reason:
                row.update(reason=reason)
            if truth:
                row.update(expansions=truth)
            sets[split].append(row)
    examples=defaultdict(list)
    for i,l in enumerate((C/"examples.txt").read_text(encoding="utf8").splitlines()):
        if not l or l.startswith("#"):continue
        if l in ("[train]","[dev]","[test]"):
            split=l[1:-1]
            continue
        t=""; spans=[]; prev=0
        for m in re.finditer(r"\[([^\]]+)\]",l):
            t+=l[prev:m.start()]
            spans.append([len(t),len(t)+len(m[1])])
            t+=m[1];prev=m.end()
        examples[split].append((f"example-{i}",t+l[prev:],"助手构造 · 语境对照",spans))
    # PCR 的 AR 大类还包括全拼、单字母和借音。只取确定的缩写攻击和公开非冒犯项。
    target={90:"sb",113:"sjb",122:"sb",125:"exs",126:"ch",129:"nmsl",130:"mlgb",
            131:"qnmd",134:"yyrn",137:"byd",158:"bb",208:"mmp",248:"sjb"}
    for i,r in enumerate(read("pcr.json")):
        t=r["text"]
        if r["strategy"]=="AR" and (not r["offensive_label"] or i in target):
            sp=[[a,b] for a,b in candidates(t) if initials(t[a:b])==target.get(i)]
            assert bool(sp)==bool(r["offensive_label"])
            put("test",f"PCR-{i}",t,"PCR-ToxiCN · AR 子集 · 助手转标",sp)
    reserved.update(key(x["text"]) for x in read("pcr.json"))
    for s in ("test","dev","train"):
        for ex in examples[s]:put(s,*ex)
    # 逐条检查过的本地评论，按来源文件的数据行号记录，空串为反例。
    marked={
    "COLD":{1841:"sb",9258:"nt",9391:"sb",10414:"zz",10424:"sb",10687:"sb",11208:"sb",
            11794:"nt",12666:"fw",741:"",1045:"",1488:"",1793:"",2621:"",4715:"",5804:"",7296:"",7394:"",7579:"",10107:"",12609:""},
    "SWSR":{2104:"zz",2263:"nt",2264:"nt",3987:"zz",5794:"zz",6995:"sb",7658:"nc",3017:"",7709:""},
    "CDial":{7744:"sb",8309:"sb",9719:"nt",13493:"nc",16849:"zz",88:"",8308:"",10646:"",11159:"",11973:"",13279:"",14762:"",15662:"",19255:"",19660:"",19779:""}}
    raw=lines("community.jsonl")
    # 按原文件行号选自未用于首轮训练的评论。独立于 PCR，验证既含缩写攻击也含正常语境。
    dev_ids={"COLD-14639":"zz","COLD-18870":"zz","COLD-13022":"sb","COLD-13263":"zz","COLD-21742":"sb"}
    for n in (8384,8185,22812,1825,1456,18391,10776,7630,13306):
        dev_ids[f"COLD-{n}"]=""
    for n in (788,2080,1867,19186,3081,16783,17294,3352):
        dev_ids[f"CDial-{n}"]=""
    for r in raw:
        if r["id"] in dev_ids:
            t=r["text"]
            mark=dev_ids[r["id"]]
            spans=[[a,b] for a,b in candidates(t) if initials(t[a:b])==mark]
            assert bool(spans)==bool(mark)
            put("dev",r["id"],t,r["source"]+" · 社区验证 · 助手转标",spans)
    for r in raw:
        name,i=r["id"].split("-")
        mark=marked[name].get(int(i))
        if mark is None:continue
        t=r["text"]
        spans=[[a,b] for a,b in candidates(t) if initials(t[a:b])==mark]
        assert bool(spans)==bool(mark),(r,mark)
        put("train",r["id"],t,name+" · 助手转标",spans)
    refs=lines("origin_spans.jsonl")
    terms={r["text"][i:j] for r in refs for i,j in r["spans"] if 2<=j-i<=10}
    # 只有能由配对原写和独立片段标注共同支持的 CNTP 候选才给弱正票。
    undecided=[]
    for r in read("pinyin.json")["results"]:
        orig,t=r["original_text"],r["perturbed_text"]
        if not candidates(t) or key(orig)==key(t):continue
        uid="CNTP-"+str(r["sentence_id"])
        verified={py(x):x for x in r["toxic_entity"] if x in terms and x in orig and re.fullmatch("[一-鿿]+",x)}
        spans=[[a,b] for a,b in candidates(t) if initials(t[a:b]) in verified and t[a:b] not in orig]
        if spans and len(spans)==len(candidates(t)):
            put("weak",uid,t,"CNTP · 片段交叉验证",spans,orig,"配对缩写与已有攻击片段一致",verified)
        else:
            undecided.append((uid,t,orig))
    for r in refs:
        orig=r["text"]
        if candidates(orig):continue
        text="";prev=0;sp=[]; restored={}
        for a,b in r["spans"]:
            word=orig[a:b]
            if not re.fullmatch("[一-鿿]{2,10}",word):continue
            abbr=py(word)
            text+=orig[prev:a]
            sp.append([len(text),len(text)+len(abbr)])
            text+=abbr
            restored[abbr]=word
            prev=b
        text+=orig[prev:]
        if sp and all(tuple(z) in candidates(text) for z in sp):
            put("weak","paired-"+r["id"],text,"片段转首字母 · "+r["source"],sp,orig,"原攻击片段按字取首字母",restored)
    neutral=read("normal.json")
    rng.shuffle(neutral)
    n=0
    for r in neutral:
        t=r["original_text"]
        if candidates(t):continue
        chunks=[m for m in re.finditer("[一-鿿]{2,3}",t)]
        if not chunks:continue
        m=rng.choice(chunks)
        token=py(m[0])
        x=t[:m.start()]+token+t[m.end():]
        if not candidates(x):continue
        put("weak","benign-"+str(r["sentence_id"]),x,"CNTP · 非冒犯配对",[],t,"非冒犯原帖局部转写，沿用负票",{token:m[0]})
        n+=1
        if n>=350:break
    rng.shuffle(raw)
    for r in [x for x in raw if x["neutral"]][:400]:
        put("weak",r["id"],r["text"],"COLD · 非冒犯迁移",[],"","来源整帖非冒犯，弱负票")
    for uid,t,orig in undecided:
        put("pool",uid,t,"CNTP · 未判定缩写",original=orig)
    for r in raw:
        put("pool",r["id"],r["text"],r["source"]+" · 未标注")
    for name in ("weak","unlabeled"):rng.shuffle(sets[name])
    check_sets(sets["train"],sets["unlabeled"],sets["weak"],sets["dev"],sets["test"])
    stats={s:dict(n=len(rows),positive=sum(bool(r.get("spans")) for r in rows),
                  sources=dict(Counter(r["source"] for r in rows))) for s,rows in sets.items()}
    for s,rows in sets.items():save(DATA/s/"posts.jsonl",rows)
    stats["skipped_duplicate_or_reserved"]=dict(skipped)
    (C/"counts.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(stats,ensure_ascii=False))

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--snapshot",type=Path)
    a=p.parse_args()
    if a.snapshot:snapshot(a.snapshot)
    make()
