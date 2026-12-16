"""Validate the installed expansion, source mapping, split isolation and preview."""
from collections import Counter
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys
from opencc import OpenCC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from spans.model import text_key, read_posts


def verify():
    info = json.loads((HERE/"manifest.json").read_text(encoding="utf8"))
    for base, files in [(ROOT.parent,info["inputs_sha256"]), (ROOT/"data",info["outputs_sha256"])]:
        for name, expected in files.items():
            assert sha256((base / name).read_bytes()).hexdigest() == expected, name
    with (HERE/"records.csv").open("r",encoding="utf-8-sig",newline="") as f:
        manifest=list(csv.DictReader(f))
    index={r["id"]:r for r in manifest}
    assert len(index)==len(manifest)
    groups, seen, keys, ids = {}, {}, {}, set()
    counts = Counter()
    cc = OpenCC("t2s")
    for split in ("train","test","unlabeled"):
        rows=read_posts(ROOT/"data"/split,require_labels=split!="unlabeled")
        assert len(rows)==info["totals"][split]
        keys[split]=set()
        for row in rows:
            uid, text, spans = row["id"],row["text"],row["spans"]
            assert uid not in ids, uid
            ids.add(uid)
            if split=="unlabeled":
                assert spans is None
            k=text_key(text)
            keys[split].add(k)
            canonical=text_key(cc.convert(text))
            assert seen.setdefault(canonical,split)==split, uid
            if not uid.startswith("v1-"):
                continue
            m=index.pop(uid)
            assert m["split"]==split
            assert sha256(text.encode()).hexdigest()==m["text_sha256"]
            assert groups.setdefault(m["group"],split)==split
            kind = "raw" if spans is None else "pos" if spans else "neg"
            counts[f"{split}/{m['corpus']}/{kind}"]+=1
        print(split,len(rows),"unique",len(keys[split]),"positive",sum(bool(r["spans"]) for r in rows))
    assert not index and dict(counts)==info["counts"]
    for a,b in (("train","test"),("train","unlabeled"),("unlabeled","test")):
        assert keys[a].isdisjoint(keys[b])
    weak=json.loads((HERE/"weak_preview.json").read_text(encoding="utf8"))
    inputs = [p for split in ("train","unlabeled") for p in (ROOT/"data"/split).glob("*.jsonl")]
    digest=sha256()
    for path in sorted(inputs):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    assert weak["input_sha256"]==digest.hexdigest()
    assert weak["teacher_sha256"]==sha256((ROOT/"spans/model.py").read_bytes()).hexdigest()
    posts=weak["rows"]
    assert len(posts)==weak["positives"]+weak["negatives"]
    assert sum(bool(r["spans"]) for r in posts)==weak["positives"]
    assert len({text_key(row["text"]) for row in posts})==len(posts)
    pool={r["id"]:r["text"] for r in read_posts(ROOT/"data/unlabeled")}
    for row in posts:
        assert pool[row["id"]]==row["text"]
        end=0
        for a,b in row["spans"]:
            assert end<=a<b<=len(row["text"])
            end=b
    print("PASS",len(manifest),"new rows;",len(posts),"weak candidates")


if __name__=="__main__":
    verify()
