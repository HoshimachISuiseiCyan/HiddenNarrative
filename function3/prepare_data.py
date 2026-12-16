"""准备单帖二分类材料，保留官方验证/测试划分，剔除同文泄漏。"""
from hashlib import sha256
from pathlib import Path
import json
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NAMES = ("train", "unlabeled", "dev", "test")


def key(text):
    value = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(value.encode()).hexdigest()


def prepare():
    paths = [DATA / f"{name}.csv" for name in NAMES]
    if all(p.is_file() for p in paths):
        return
    if any(p.exists() for p in paths):
        raise ValueError("缺少部分数据文件，请从备份恢复，避免覆盖人工修改。")
    sources = []
    for split, official in (("test","test"), ("dev","val"), ("train","train")):
        src = DATA / "source" / "CCPC" / f"ccpc_1.0_{official}.csv"
        df = pd.read_csv(src, dtype=str, keep_default_na=False)
        df = df.rename(columns={"文本":"text","最终标注":"strength","来源":"source"})
        if not df.strength.isin(list("0123")).all():
            raise ValueError("CCPC 出现未知强度")
        df = df.loc[df.text.str.strip().ne(""), ["text","strength","source"]].copy()
        df["id"] = df.text.map(key)
        df["split"] = split
        sources.append(df)
    all_rows = pd.concat(sources, ignore_index=True)
    # 同文强度有冲突时删除整组；其余重复优先保留官方测试、其次验证。
    clean = all_rows[all_rows.groupby("id").strength.transform("nunique").eq(1)].drop_duplicates("id")
    clean = clean[["id","text","source","strength","split"]]
    rows = {n: clean[clean.split.eq(n)].drop(columns="split") for n in ("train","dev","test")}
    seed, pool = train_test_split(rows["train"], train_size=0.25, stratify=rows["train"].strength,
                                  random_state=42)
    rows.update(train=seed, unlabeled=pool.drop(columns="strength"))
    for name, df in rows.items():
        df.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8-sig")
    print({name:len(df) for name,df in rows.items()})


def read(name):
    df = pd.read_csv(DATA/f"{name}.csv", dtype=str, keep_default_na=False)
    required = {"id","text","source"} | (set() if name=="unlabeled" else {"strength"})
    if not required <= set(df):
        raise ValueError(f"{name}.csv 缺少列 {required - set(df)}")
    if df.text.str.strip().eq("").any() or df.text.map(key).duplicated().any() or df.id.duplicated().any():
        raise ValueError(f"{name}.csv 存在空正文、重复正文或重复编号")
    if name != "unlabeled":
        if not df.strength.isin(list("0123")).all():
            raise ValueError(f"{name}.csv 的 strength 必须为 0、1、2 或 3")
        df["label"] = df.strength.ne("0").astype(int)
    return df


if __name__ == "__main__":
    prepare()
