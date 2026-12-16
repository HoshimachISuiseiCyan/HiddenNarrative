"""Rebuild the function-one reference expansion. Needs opencc-python-reimplemented==0.1.7.
Without --install, write only a separate preview directory. Never overwrite a different result.
"""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import argparse
import csv
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize
import zipfile

from opencc import OpenCC

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))
from spans.model import text_key

DATA = ROOT / "data"
SRC = ROOT.parent / "数据集"
MM = SRC / "ToxiCN_MM-main/data"
COLD = SRC / "COLDataset-main/COLDataset"
CDIAL = SRC / "CDial-Bias-main"
cc = OpenCC("t2s")
inputs = {}
out = defaultdict(list)
seen, ids, manifest = set(), set(), []
groups = {}
skip = Counter()
counts = Counter()
old_counts = Counter()
old_keys = {}
held = set()
test_index = defaultdict(set)
train_index = defaultdict(set)


def blocks(k):
    return {k[i:i+3] for i in range(len(k)-2)}


def remember(k, index):
    for block in blocks(k):
        index[block].add(k)


def similar(k, index):
    if len(k) < 6:
        return False
    hits = Counter(other for block in blocks(k) for other in index.get(block, ()))
    for other, shared in hits.items():
        if shared < 2 or min(len(k),len(other)) < 0.7*max(len(k),len(other)):
            continue
        if SequenceMatcher(None, k, other, autojunk=False).ratio() >= 0.86:
            return True
    return False

sensitive = re.compile(r'https?://|www\.|[0-9]{6,}|(?:\d{1,3}\.){3}\d{1,3}|[\w.-]+@[\w.-]+\.\w+',re.I)


def digest(value):
    return sha256(value.encode("utf8")).hexdigest()


def read(path):
    data = path.read_bytes()
    inputs[str(path.relative_to(ROOT.parent)).replace("\\", "/")] = sha256(data).hexdigest()
    return data


def csv_rows(path):
    from io import StringIO
    return list(csv.DictReader(StringIO(read(path).decode("utf-8-sig"))))


def key(text):
    return text_key(cc.convert(normalize("NFKC", text)))


def add(split, corpus, ref, text, spans, source, origin, group, method):
    k = key(text)
    if not k or k in seen or (split != "test" and k in held):
        skip["empty_or_duplicate_or_reserved"] += 1
        return False
    if similar(k, train_index if split=="test" else test_index):
        skip["similar_to_other_partition"] += 1
        return False
    if sensitive.search(text):
        skip["url_number_mail"] += 1
        return False
    if group in groups and groups[group] != split:
        skip["cross_split_group"] += 1
        return False
    row_id = f"v1-{corpus}-{ref}"
    if row_id in ids:
        raise ValueError(row_id)
    row = dict(id=row_id, text=text, source=source)
    if split != "unlabeled":
        assert spans is not None
        last = 0
        for start, end in spans:
            assert last <= start < end <= len(text)
            last = end
        row["spans"] = spans
    else:
        assert spans is None
    if split!="unlabeled":
        remember(k, test_index if split=="test" else train_index)
    seen.add(k)
    ids.add(row_id)
    groups[group] = split
    counts[(split, corpus, "raw" if spans is None else "pos" if spans else "neg")] += 1
    out[split, corpus].append(row)
    manifest.append([row_id,split,corpus,origin,method,group,digest(text)])
    return True


def labels(text, terms):
    # Decisions are for individual source records. These are not model features.
    spans = []
    for word in terms.split():
        found = [[m.start(), m.end()] for m in re.finditer(re.escape(word), text)]
        assert found, (word, text)
        spans.extend(found)
    return sorted(spans)


def selected(spec):
    chosen = {}
    for line in spec.strip().splitlines():
        term, positions = line.split(":")
        for pos in map(int, positions.split()):
            assert pos not in chosen
            chosen[pos] = term.strip()
    return chosen


# Array positions are zero-based in the pinned source. Empty terms are topic,
# exclamation, variant-only or literal-use counterexamples for this task.
rewrite = selected("""
智商是硬伤:1
傻逼:9 54 132 152 208 395 450
狗货:10
脑残:31
垃圾:33 106 247 266 297 302 340 360 415 427 443 523 526 564 622 661 673
废物:49 176 472
不要脸 杂皮 瘪三:66
小丑:79
犯贱:81 173 639 677
杂碎:82
不要脸:88 126
低能:111
巨婴:131
脑子不正常:134 151
傻子:142
杂种:177
脑子有屁:227
臭傻逼:311
蠢女人:356
畜生:412
贱男人:423
智障:440
人渣:506
无脑:566
王八蛋:721
嘴贱 垃圾:785
:6 13 15 41 44 50 52 53 55 61 73 114 117 118 146 147 149 162 171 179 180 190 221 240 273 288 322 336 351 354 366 368 382 421 441 444 460 466 469 473 475 487 498 510 553 574 578 602 613 615 617 682 722 754 784 796 798
""")

mm_selections = {
    "train":selected("""
傻逼:5 1176 1628 2005 2023 2325 2523 2547 3188 3318 3382 3822 4408 4585 5881 6248 6255 6323 6716 6939 7065 7580 8713 8959
丑八怪:52 4501
臭傻逼:448 4835
婊子:1110 5678 7325
贱人:1464 3889 8777
废物:1522 4599
傻子:1631 2231 3101 6617 7207 7720 8734 9570
智障:1715 4337 5732 6274 7371 9112
垃圾:1779 2569 8064
贱货:1922
臭不要脸:2108
傻狗:2192 2600 3235 3913 4930
愚蠢:2615
狗东西:2657 7794
臭弱智:2840
蠢:3096
大傻狗:3539
厚颜无耻:6064 9513
神经病:6203 9363
弱智:6247
臭婊子:8390
:50 259 1047 1532 1778 1942 2229 3016 3069 3091 3210 3854 4276 4397 4995 5589 6289 6509 7169 7241 7374 8407 8535 9562
"""),
    "test":selected("""
傻逼:12 31 404 547 1205 2209 2258 2271
臭傻逼:24
脑残:98 707
智障:125 1831
废物:178
大傻子:346
傻子:485 1564
大傻逼:534 2061
傻狗:645
神经病:1291
痴呆 智障 神经病:1419
蠢蛋:2290
丢人现眼:2335
脑子有泡:328
垃圾:700
猪脑子:1122
脑袋有问题:1326
:0 7 60 112 219 367 531 613 648 664 711 759 786 1031 1053 1066 1534 1616 1622 1907 2199 2248 2324
""")
}


def rewrite_rows():
    full = json.loads(read(BASE / "ToxiRewriteCN.json"))
    partitions = {}
    for split, name in [("test","test_556.json"),("train","train_1000.json")]:
        for row in json.loads(read(BASE / name)):
            text = row["toxic"]
            if text in partitions:
                assert partitions[text][0] == split
            partitions[text] = split,row
            if split == "test":
                held.update([key(text),key(row["neutral"])])
    for pos, terms in rewrite.items():
        example = full[pos]
        assert example["scenarios"] == "direct toxic sentences"
        text = example["toxic"]
        split, raw = partitions[text]
        if split == "test" and (raw["dataset"] == "COLD" or key(text) in cold_keys):
            continue
        spans = labels(text,terms)
        for left,right in spans:
            assert any(word in text[left:right] for word in example["toxic_words"])
        add(split,"rewrite",pos,text,spans,"ToxiRewriteCN · 原片段转标与辅助复核",
            f"ToxiRewriteCN.json[{pos}] / {raw['dataset']} idx={raw['idx']}",
            f"rewrite:{raw['dataset']}:{raw['idx']}","源词定位+按任务选段")


def mm_rows():
    for split in ("test", "train"):
        filename = f"{split}_data_discription_2.0.json"
        examples = json.loads(read(MM / filename))
        if split == "test":
            held.update(key(r["text"]) for r in examples)
        for pos, terms in mm_selections[split].items():
            row = examples[pos]
            text = row["text"]
            if split == "test" and key(text) in cold_keys:
                continue
            add(split, "mm", f"{split}-{pos}", text, labels(text, terms),
                "ToxiCN-MM 2.0 · 正文辅助标注", f"{filename}[{pos}]",
                "mm:"+row["path"],"助手按正文补标，未用原图文标签")
    return examples

# Restrict the broader TOCP profanity inventory to explicitly insulting expressions.
# No automatic search for additional positives in the raw posts or in the classifier.
allowed = set("賤畜 婊子 賤貨 傻逼 賤人 賤種 傻屌 臭婊子 賤狗 賤女人 賤婊子 賤婊".split())
uncertain = re.compile("支那|支拿|ㄖ笨|舔ㄖ|中共狗|男生跟婊子在一起|洨日|洨狼|閪|婊子騎士|婊子天使|五毛|台獨|吱|[0-9]{4}|母豬|皇民|綠蛆|黨|共匪|畜牲|人渣|智障|白痴|垃圾|廢物|低能|雜種|破麻|賤民|賤種人|賤男|賤逼|白癡|賤婊子配|腦殘|畜生|智缺|白爛|狗雜|去死|幹你|北七|死全家|狗屎|死胖|弱智|笨蛋|爛人|臭狗|智商|賤貨色|爛貨|醜女|[A-Za-z]{5,}")
clean_negative = re.compile("屌|幹你|幹妳|賤|傻|娘|操你|蠢|婊|低能|智障|機掰|雞掰|機八|垃圾|豬|廢|狗|腦|笨|白癡|渣|死|糞|屁|畜|滾|弱智|白痴|醜|智商|破麻|魯蛇|肥宅|臭|垃圾|智缺|王八|三小|低智|可悲|可憐|有病|吃屎|垃圾|雜碎|智力|警告|精障|低端|廢物|白目|蛆|孬|廢柴|下流|混蛋|丟臉")
exclude_tocp = {"04907_253","07258_25256","00308_65","02405_64","00177_192"}


def tocp_rows():
    from io import BytesIO
    with zipfile.ZipFile(BytesIO(read(BASE/"TOCP_v1.0.zip"))) as archive:
        raw = json.loads(archive.read("TOCP_v1.0.json"))
    count, threads = Counter(), Counter()
    for row in sorted(raw, key=lambda r:digest("tocpv1:"+r["ID"])):
        original = row["original_sentence"]
        if not 5 <= len(original) <= 36 or uncertain.search(original) or row["ID"] in exclude_tocp:
            continue
        group = "tocp:"+digest(row["source_link"])
        split = "test" if int(group[5:13],16)%4 == 0 else "train"
        text = cc.convert(original)
        if len(original) != len(text) or (split=="test" and key(text) in cold_keys):
            continue
        spans, terms = [], []
        for part in row["profane_expression"]:
            a,b = part["start"],part["end"]
            term = part["orginal_expression"]
            if (term not in allowed or original[a:b]!=term or text[a:b]!=cc.convert(term)
                    or (spans and a < spans[-1][1])):
                break
            spans.append([a,b])
            terms.append(term)
        else:
            if len(spans)>3 or (not spans and clean_negative.search(original)):
                continue
            # Reject additional unmarked occurrences rather than inventing offsets.
            if any(original.count(t)!=terms.count(t) for t in set(terms)):
                continue
            if threads[group]>=6:
                continue
            name=terms[0] if terms else ""
            cap=(18 if split=="test" else 52) if terms else (70 if split=="test" else 220)
            if count[split,name]>=cap:
                continue
            if add(split,"tocp",row["ID"],text,spans,f"TOCP 1.0 · {row['source_website']} · 繁转简参考",
                   row["ID"],group,"作者区间筛选+繁转简校验" if terms else "源空区间筛选+繁转简"):
                count[split,name]+=1
                threads[group]+=1


def pool_rows(mm_train):
    for pos,r in enumerate(mm_train):
        text=r["text"]
        if pos not in mm_selections["train"] and 5<=len(text)<=100 and re.search("[一-鿿]",text):
            add("unlabeled","mm",f"pool-{pos}",text,None,"ToxiCN-MM 2.0 · 训练正文",
                f"train_data_discription_2.0.json[{pos}]","mm:"+r["path"],"仅 text")
    # Only standalone replies from the original training split. Cap each question to limit repeated topics.
    rows=csv_rows(CDIAL/"train.csv")
    questions=Counter()
    for pos,r in sorted(enumerate(rows),key=lambda pair:digest("cdial:"+pair[1]["idx"])):
        text=r["a"]
        if (r["split"]!="train" or r["context"]!="0" or not 6<=len(text)<=100
                or not re.search("[一-鿿]",text) or questions[r["q"]] >= 40):
            continue
        if add("unlabeled","cdial",pos,text,None,"CDial-Bias · 训练回复正文",
               f"train.csv[{pos}] idx={r['idx']}","cdial:"+digest(r["q"]),"仅 a"):
            questions[r["q"]] += 1
        if len(out["unlabeled","cdial"])==6000:
            break


def run(install):
    global cold_keys
    for split in ("train","test","unlabeled"):
        original=[]
        for path in sorted((DATA/split).glob("*.jsonl")):
            if path.name.startswith("expansion_v1_"):
                continue
            rows=[json.loads(line) for line in read(path).decode("utf-8-sig").splitlines() if line.strip()]
            ids.update(row["id"] for row in rows)
            original.extend(key(row["text"]) for row in rows)
        old_counts[split] = len(original)
        old_keys[split] = set(original)
        seen.update(original)
        for k in original:
            remember(k, test_index if split=="test" else train_index)
    # COLD was used by the frozen backbone; never use it as fresh evaluation.
    cold_keys = {key(r["TEXT"]) for sp in ("train","dev","test") for r in csv_rows(COLD/f"{sp}.csv")}
    mm_train=mm_rows()
    rewrite_rows()
    tocp_rows()
    pool_rows(mm_train)
    import io
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["id","split","corpus","source_record","annotation","group","text_sha256"])
    writer.writerows(manifest)
    files = {}
    for (split,corpus),rows in sorted(out.items()):
        rows.sort(key=lambda r:digest(r["id"]))
        files[f"{split}/expansion_v1_{corpus}.jsonl"]="".join(
            json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    report = {"inputs_sha256":inputs,"original":dict(old_counts),
              "counts":{"/".join(k):v for k,v in sorted(counts.items())},
              "totals":{sp:old_counts[sp]+sum(len(v) for (s,_),v in out.items() if s==sp) for sp in old_counts},
              "outputs_sha256":{k:sha256(v).hexdigest() for k,v in files.items()}}
    print(report["counts"],report["totals"],flush=True)
    dest=DATA if install else BASE/"preview"
    files = {dest/k:v for k,v in files.items()}
    doc = BASE if install else dest
    files[doc/"records.csv"]=stream.getvalue().encode("utf-8-sig")
    files[doc/"manifest.json"]=(json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode()
    for path,raw in files.items():
        if install and path.exists() and path.read_bytes()!=raw:
            raise RuntimeError(f"Existing file differs: {path}")
    for path,raw in files.items():
        if not path.exists() or not install:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--install",action="store_true")
    run(parser.parse_args().install)

