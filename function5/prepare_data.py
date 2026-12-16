"""从 CDial-Bias 筛选能脱离上文解读的答句，保留官方验证与测试边界。"""
import os
# 限制 BLAS 初始线程数，避免低内存机器按全部核心预留工作区。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from hashlib import sha256
import json
from pathlib import Path
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "source" / "CDial-Bias"
CORE = ["id", "text", "source"]
NAMES = ("train", "unlabeled", "dev", "test")


def key(text):
    normalized = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(normalized.encode()).hexdigest()


def prepare():
    paths = [DATA / f"{name}.csv" for name in NAMES]
    if all(path.is_file() for path in paths):
        return
    if any(path.exists() for path in paths):
        raise ValueError("工作数据只剩部分文件。请恢复缺失文件，或备份并移走四份工作 CSV 再重建。")
    pieces, raw_keys, counts = {}, {}, {}
    for name, official in (("test", "test"), ("dev", "val"), ("train", "train")):
        # 保留测试文件的字面 NA，只有 datatype=0 的无关样本能将其映射为反例。
        raw = pd.read_csv(RAW / f"{official}.csv", dtype=str, keep_default_na=False)
        raw_keys[name] = set(raw.a.map(key))
        independent = raw.context.eq("0") & raw.a.str.strip().ne("")
        valid = raw.attitude.isin(["1", "2", "3"]) | (raw.attitude.isin(["0", "NA"]) & raw.datatype.eq("0"))
        rows = raw.loc[independent & valid].rename(columns={"idx": "id", "a": "text"}).copy()
        rows["source"] = "CDial-Bias"
        rows["label"] = rows.attitude.eq("1").astype(int)
        rows["key"] = rows.text.map(key)
        pieces[name] = rows[CORE + ["label", "attitude", "topic", "key"]]
        counts[name] = {"raw": len(raw), "eligible": len(rows), "eligible_positive": int(rows.label.sum())}
    # 标签冲突的同文整体跳过。相同答案优先留给官方测试、其次验证，
    # 即使某条评估答句依赖上文被排除了，它也不会流入训练池。
    annotated = pd.concat(pieces.values(), ignore_index=True)
    different = annotated.groupby("key").label.nunique()
    conflicts = set(different[different.gt(1)].index)
    reserved = set()
    for name in ("test", "dev", "train"):
        rows = pieces[name]
        clean = rows.loc[~rows.key.isin(conflicts | reserved)].drop_duplicates("key")
        pieces[name] = clean.drop(columns="key")
        counts[name].update(retained=len(clean), retained_positive=int(clean.label.sum()))
        reserved.update(raw_keys[name])
    seed, pool = train_test_split(pieces["train"], train_size=0.60, stratify=pieces["train"].label,
                                  random_state=42)
    parts = {"train": seed, "unlabeled": pool[CORE], "dev": pieces["dev"], "test": pieces["test"]}
    for name, rows in parts.items():
        rows.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8-sig")
    counts["splits"] = {name: len(rows) for name, rows in parts.items()}
    (DATA / "preparation.json").write_text(json.dumps(counts, indent=2), encoding="utf8")
    print(json.dumps(counts, ensure_ascii=False), flush=True)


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
        raise ValueError(f"{name}.csv 的 label 必须为 0 或 1")
    frame["label"] = frame.label.astype(int)
    for column in ("attitude", "topic"):
        if column not in frame:
            frame[column] = ""
    return frame


if __name__ == "__main__":
    prepare()
