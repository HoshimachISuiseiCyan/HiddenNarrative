"""从本地原帖和关键词改写构造弱标注；相同原帖的所有写法进入同一集合。"""
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCE = DATA / "source" / "ToxiCloakCN"
SPLITS = ("train", "dev", "test")
FIELDS = ["id", "family", "text", "original", "kind", "toxic", "label", "spans", "source"]


def text_key(text):
    """用于去重及划分。训练、页面和位置标注始终使用原文。"""
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def edits(original, variant):
    """弱位置只标出改写文本里实际新增或替换的字符。"""
    return [(a, b) for tag, _, _, a, b in SequenceMatcher(None, original, variant, autojunk=False).get_opcodes()
            if tag in ("replace", "insert") and a < b]


def make_splits():
    base = pd.read_csv(SOURCE / "base_data.tsv", sep="\t", keep_default_na=False)
    variants = {}
    for kind, name in (("谐音改写", "homo_keyword.csv"), ("表情改写", "emoji_keyword.csv")):
        frame = pd.read_csv(SOURCE / "Only_Keywords" / name, keep_default_na=False)
        if not frame["label"].equals(base["toxic"]):
            raise ValueError(f"{name} 的标签或行数与原帖不一致。")
        variants[kind] = (frame["text"].tolist(), name)

    # 两个不同原帖若归一化后共享同一条正文或改写，也须合并为一个家族。
    parent = list(range(len(base)))

    def family(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    records = []
    for i, (original, toxic) in enumerate(base[["content", "toxic"]].itertuples(index=False, name=None)):
        candidates = [("原写", original, "base_data.tsv")]
        candidates.extend((kind, texts[i], name) for kind, (texts, name) in variants.items())
        for kind, text, name in candidates:
            key = text_key(text)
            if not key or (kind != "原写" and key == text_key(original)):
                continue
            changes = edits(original, text) if kind != "原写" else []
            if kind != "原写" and not changes:
                continue
            other = first.setdefault(key, i)
            parent[family(i)] = family(other)
            records.append(dict(group=i, key=key, text=text, original=original, kind=kind,
                                toxic=int(toxic), label=int(bool(changes) and toxic == 1),
                                spans=json.dumps(changes), source=f"ToxiCloakCN/{name}"))

    grouped = defaultdict(list)
    for row in records:
        grouped[row["key"]].append(row)
    kept = []
    for key, rows in grouped.items():
        # 同文标签冲突时不把它当成训练答案。
        if len({(r["toxic"], r["label"], bool(json.loads(r["spans"]))) for r in rows}) != 1:
            continue
        row = rows[0]
        row["id"] = sha256(key.encode()).hexdigest()[:16]
        row["family"] = f"f{family(row['group']):05d}"
        kept.append(row)
    df = pd.DataFrame(kept)[FIELDS]
    labels = df.groupby("family")["label"].max()
    train, held = train_test_split(labels.index, test_size=0.30, random_state=42, stratify=labels)
    dev, test = train_test_split(held, test_size=0.50, random_state=42, stratify=labels.loc[held])
    return {s: df[df.family.isin(ids)].reset_index(drop=True)
            for s, ids in zip(SPLITS, (train, dev, test))}


def read_split(split):
    path = DATA / f"{split}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(FIELDS) <= set(df) or df.empty:
        raise ValueError(f"{path.name} 需要非空数据及列 {', '.join(FIELDS)}")
    for col in ("toxic", "label"):
        if not df[col].isin(["0", "1"]).all():
            raise ValueError(f"{path.name} 的 {col} 只能是 0 或 1")
        df[col] = df[col].astype(int)
    if df.id.duplicated().any() or df.text.map(text_key).duplicated().any():
        raise ValueError(f"{path.name} 有重复编号或重复正文。")
    for row in df.itertuples():
        if not row.family.strip() or not text_key(row.text) or not row.id.strip():
            raise ValueError(f"{path.name} 有空的家族、正文或编号。")
        try:
            spans = json.loads(row.spans)
            if not isinstance(spans, list):
                raise ValueError()
            previous = 0
            for a, b in spans:
                if type(a) is not int or type(b) is not int or not previous <= a < b <= len(row.text):
                    raise ValueError()
                previous = b
            if row.label != int(bool(spans) and bool(row.toxic)):
                raise ValueError()
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path.name} 的 {row.id} 位置或标签有误。label=1 需要有害且有改写。") from error
    return df


def disjoint(*frames):
    """用户补充 CSV 后再次防止同一原帖家族或同文跨集合。"""
    seen_ids, seen_families, seen_texts = set(), set(), set()
    for frame in frames:
        ids, families = set(frame.id), set(frame.family)
        texts = set(frame.text.map(text_key)) | {text_key(x) for x in frame.original if x.strip()}
        if ids & seen_ids or families & seen_families or texts & seen_texts:
            raise ValueError("不同数据集合存在相同的编号、原帖或改写家族，请调整划分。")
        seen_ids.update(ids)
        seen_families.update(families)
        seen_texts.update(texts)


def prepare():
    paths = [DATA / f"{s}.csv" for s in SPLITS]
    if all(p.is_file() for p in paths):
        return
    if any(p.exists() for p in paths):
        raise ValueError("数据划分不完整，请先恢复缺失的 CSV，以免覆盖已编辑的数据。")
    splits = make_splits()
    disjoint(*splits.values())
    with TemporaryDirectory(dir=DATA) as directory:
        for name, data in splits.items():
            data.to_csv(Path(directory) / f"{name}.csv", index=False, encoding="utf-8-sig")
        for path in paths:
            (Path(directory) / path.name).replace(path)


if __name__ == "__main__":
    prepare()
    frames = [read_split(s) for s in SPLITS]
    disjoint(*frames)
    for s, df in zip(SPLITS, frames):
        print(f"{s}: {len(df)} 条，{df.family.nunique()} 个原帖家族，{df.label.sum()} 条弱正例")
