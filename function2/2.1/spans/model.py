"""函数 2.1 使用正文的 Unicode 码点坐标。"""
import json
import re
from pathlib import Path
from unicodedata import category, normalize

DATA = Path(__file__).resolve().parents[1]/"data"
LOW, HIGH = .25, .75
LETTER = r"[a-zA-ZＡ-Ｚａ-ｚ]"
# 允许 s.b、n m s l。普通英文词组之间不跨词合并。
WORD = re.compile(rf"(?<!{LETTER})(?:{LETTER}(?:[.．·_\- \t]{{1,2}}{LETTER})+|{LETTER}{{2,}})(?!{LETTER})")
def initials(s):
    return "".join(re.findall("[a-z]", normalize("NFKC", s).lower()))

def candidates(text):
    return [m.span() for m in WORD.finditer(text) if 2 <= len(initials(m[0])) <= 10]

def text_key(text):
    return "".join(c for c in normalize("NFKC", text).casefold()
                   if not c.isspace() and not category(c).startswith("P"))

def read_posts(directory, require_labels=False):
    rows = []
    for file in sorted(directory.glob("*.jsonl")):
        for i, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines(),1):
            if not line.strip():
                continue
            r = json.loads(line)
            t, spans = r["text"], r.setdefault("spans",None)
            r.setdefault("source",file.name)
            r.setdefault("id",f"{file.stem}-{i}")
            if not text_key(t) or (require_labels and spans is None):
                raise ValueError(f"{file.name} 第 {i} 行缺正文或参考位置")
            if spans is not None and (not isinstance(spans,list) or
                    any((a,b) not in candidates(t) for a,b in spans) or
                    spans != [list(k) for k in sorted(set(map(tuple,spans)))]):
                raise ValueError(f"{file.name} 第 {i} 行需圈完整缩写，不可重叠")
            rows.append(r)
    return rows

def check_sets(train, pool, weak, dev, test):
    seen = {}
    membership = {}
    for split, rows in (("训练",train+pool),("验证",dev),("测试",test)):
        local = set()
        for row in rows:
            key = text_key(row["text"])
            if key in local:
                raise ValueError(f"重复正文 {row['id']}")
            local.add(key)
            for k in (key, row.get("family"), text_key(row.get("original",""))):
                if k and seen.setdefault(k,split)!=split:
                    raise ValueError(f"{row['id']} 与其他集合存在同文或同源冲突")
    membership = {r["text"]:r for r in pool}
    if len({text_key(r["text"]) for r in weak})!=len(weak):
        raise ValueError("配对弱标签重复")
    for r in weak:
        src = membership.get(r["text"])
        if not src or src.get("family")!=r.get("family") or src["id"]!=r["id"]:
            raise ValueError(f"{r['id']} 与未标注池不匹配，请核对配对标签")
    if not dev or not test:
        raise ValueError("请保留独立的验证和测试集")

def evaluate(rows,predictions,bundle):
    seen = set(bundle["used_keys"])
    hits = proposed = expected = novel = correct_novel = covered = correct = n = 0
    for row,p in zip(rows,predictions,strict=True):
        k=text_key(row["text"])
        if k in seen or row["spans"] is None:
            continue
        seen.add(k)
        n+=1
        gold, pred = set(map(tuple,row["spans"])),set(map(tuple,p["spans"]))
        new = {(a,b) for a,b in gold if initials(row["text"][a:b]) not in bundle["seen_terms"]}
        hits+=len(gold & pred)
        proposed+=len(pred)
        expected+=len(gold)
        novel+=len(new)
        correct_novel+=len(pred & new)
        if p["vote"]!=-1:
            covered+=1
            correct+=int(p["vote"]==bool(gold))
    return dict(n=n,hits=hits,proposed=proposed,expected=expected,unseen_hits=correct_novel,
                unseen_total=novel,covered=covered,correct=correct)
