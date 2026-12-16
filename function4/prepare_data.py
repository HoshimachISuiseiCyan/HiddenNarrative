"""将 STATE-ToxiCN 的多组人工四元组转换为函数四整帖标签，并准备独立划分。"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "source" / "STATE-ToxiCN"
NAMES = ("train", "unlabeled", "dev", "test")
IDENTITIES = {"Region", "Racism", "Sexism", "LGBTQ"}
CORE = ["id", "text", "source"]


def key(text):
    """只用于查重，保留原文供训练与人工回查。"""
    normalized = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(normalized.encode()).hexdigest()


def derive(record):
    # 遍历所有 Q 编号，避免只看到第一组而漏掉后面的身份攻击。
    indices = sorted({int(m[1]) for name in record if (m := re.match(r"^Q(\d+) ", name))})
    quads = [{field: str(record.get(f"Q{i} {field}", "")).strip()
              for field in ("Target", "Argument", "Group", "hateful")} for i in indices]
    groups = set()
    for quad in quads:
        if quad["hateful"] == "hate":
            groups.update(IDENTITIES.intersection(g.strip() for g in quad["Group"].split(",")))
    if groups and str(record["sen_hate"]) == "1":
        label = 1
    elif quads and str(record["sen_hate"]) == "0" and all(q["hateful"] == "non-hate" for q in quads):
        label = 0
    else:
        return None
    return {"id": str(record["id"]), "text": record["content"], "source": record["platform"],
            "label": label, "groups": ",".join(sorted(groups)), "annotation": json.dumps(quads, ensure_ascii=False)}


def prepare():
    paths = [DATA / f"{name}.csv" for name in NAMES]
    if all(p.is_file() for p in paths):
        return
    if any(p.exists() for p in paths):
        raise ValueError("四份工作数据不齐，请先恢复文件；如需重建，请先备份并移走四份工作 CSV。")
    pieces, reserved, stats = {}, set(), {}
    # 官方测试正文即使因标注不明被排除，也不能转进训练材料。
    for split in ("test", "train"):
        records = json.loads((RAW / f"{split}.json").read_text(encoding="utf8"))
        seen = {}
        why = Counter()
        for rec in records:
            text = rec["content"]
            digest = key(text)
            if not text.strip():
                why["blank"] += 1
            elif digest in reserved:
                why["overlap_official_test"] += 1
            else:
                seen.setdefault(digest, []).append(derive(rec))
        kept = []
        for rows in seen.values():
            if any(r is None for r in rows):
                why["uncertain_or_conflict"] += len(rows)
            elif len({r["label"] for r in rows}) != 1:
                why["conflicting_label"] += len(rows)
            else:
                kept.append(rows[0])
                why["duplicate"] += len(rows)-1
        if split == "test":
            reserved = {key(rec["content"]) for rec in records}
        pieces[split] = pd.DataFrame(kept)
        stats[split] = {"raw": len(records), "retained": len(kept), "excluded": dict(why)}
    # 在官方训练部分内部划验证集，再分种子与未标注池，全部按正负比例分层。
    remaining, dev = train_test_split(pieces["train"], test_size=0.15, random_state=42,
                                      stratify=pieces["train"].label)
    seed, pool = train_test_split(remaining, train_size=0.35, random_state=42, stratify=remaining.label)
    parts = {"train": seed, "unlabeled": pool[CORE], "dev": dev, "test": pieces["test"]}
    for name, frame in parts.items():
        frame.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8-sig")
    stats["splits"] = {name: len(frame) for name, frame in parts.items()}
    (DATA / "preparation.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(json.dumps(stats, ensure_ascii=False), flush=True)


def read(name):
    frame = pd.read_csv(DATA / f"{name}.csv", dtype=str, keep_default_na=False)
    required = set(CORE) if name == "unlabeled" else set(CORE + ["label"])
    if required.difference(frame):
        raise ValueError(f"{name}.csv 缺少列 {required.difference(frame)}")
    if frame.id.str.strip().eq("").any() or frame.id.duplicated().any():
        raise ValueError(f"{name}.csv 有空编号或重复编号")
    if frame.text.str.strip().eq("").any() or frame.text.map(key).duplicated().any():
        raise ValueError(f"{name}.csv 有空正文或重复正文")
    if name == "unlabeled":
        return frame[CORE]
    if not frame.label.isin(["0", "1"]).all():
        raise ValueError(f"{name}.csv 的 label 应为 0 或 1")
    frame["label"] = frame.label.astype(int)
    for col in ("groups", "annotation"):
        if col not in frame:
            frame[col] = ""
    return frame


if __name__ == "__main__":
    prepare()
