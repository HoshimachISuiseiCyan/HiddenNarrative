"""学习原文字符上的侮辱片段。所有位置使用原始 Python 字符串的左闭右开区间。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import category

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from unicodedata import normalize


def text_key(text: str) -> str:
    """与原项目保持相同的正文去重规则。"""
    return "".join(ch for ch in normalize("NFKC", text).casefold()
                   if not ch.isspace() and not category(ch).startswith("P"))


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
MODEL = ROOT / "results" / "model.joblib"
LOW, HIGH = 0.25, 0.75
CHAR_THRESHOLD = 0.55


def read_posts(directory: Path, *, require_labels: bool = False) -> list[dict]:
    """每个目录可放多个 UTF-8 JSONL 文件。未提供 spans 表示尚未标注。"""
    posts = []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    text = item["text"]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("text 需要非空正文")
                    spans = item.get("spans")
                    if require_labels and spans is None:
                        raise ValueError("训练样本需要 spans；未标注帖请放入 unlabeled")
                    if spans is not None:
                        if not isinstance(spans, list):
                            raise ValueError("spans 需要为位置对的列表")
                        previous = 0
                        for start, end in spans:
                            if type(start) is not int or type(end) is not int or not previous <= start < end <= len(text):
                                raise ValueError("片段位置越界、顺序错误或重叠")
                            previous = end
                    posts.append({"id": str(item.get("id", f"{path.stem}-{number}")), "text": text,
                                  "spans": spans, "source": str(item.get("source", path.name))})
                except (TypeError, KeyError, ValueError) as error:
                    raise ValueError(f"{path.name} 第 {number} 行：{error}") from error
    return posts


def char_features(text: str) -> list[dict]:
    """学习当前字、邻字和局部组合。生成特征时保留原文字符位置。"""
    padded = ["<始>"] * 2 + list(text) + ["<末>"] * 2
    features = []
    for index in range(len(text)):
        a, b, c, d, e = padded[index:index + 5]
        features.append({"字类": category(c), "前类": category(b) if len(b) == 1 else b,
                         "后类": category(d) if len(d) == 1 else d, "字": c, "前字": b, "后字": d, "左二": a, "右二": e,
                         "左对": b+c, "右对": c+d, "左境": a+b, "右境": d+e,
                         "三字": b+c+d, "左右": b+"|"+d})
    return features


def fit_model(rows: list[dict], weights: list[float]):
    """只用已标注字符拟合模型。伪标签的样本权重较低。"""
    features, targets, sample_weights = [], [], []
    for row, weight in zip(rows, weights, strict=True):
        text = row["text"]
        labels = np.zeros(len(text), dtype=int)
        for start, end in row["spans"]:
            labels[start:end] = 1
        features.extend(char_features(text))
        targets.extend(labels)
        sample_weights.extend([weight] * len(text))
    if len(set(targets)) != 2:
        raise ValueError("训练集需要同时含有侮辱片段和普通字符。")
    model = make_pipeline(DictVectorizer(), LogisticRegression(C=4, solver="liblinear", random_state=42))
    model.fit(features, targets, logisticregression__sample_weight=sample_weights)
    return model


def spans_above(probabilities: np.ndarray, threshold: float) -> list[list[int]]:
    """合并相邻命中字符；区间可直接在原文切片和高亮。"""
    selected = probabilities >= threshold
    edges = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    return edges.reshape(-1, 2).tolist()


def inspect_post(model, text: str) -> dict:
    if not text.strip():
        return {"vote": -1, "score": None, "spans": []}
    probabilities = model.predict_proba(char_features(text))[:, 1]
    score = float(probabilities.max())
    spans = spans_above(probabilities, CHAR_THRESHOLD)
    vote = 1 if score >= HIGH else 0 if score <= LOW else -1
    return {"vote": vote, "score": score, "spans": spans}


def prepare_training(directory: Path = DATA, corrections=None):
    """先用片段标注学一个教师，再挑选高置信未标注帖做一次降权自训练。"""
    seeds = read_posts(directory / "train", require_labels=True)
    if corrections:
        import review_store as review
        pool = read_posts(directory / "unlabeled")
        held = read_posts(directory / "test")
        review.check_source(corrections, [r["text"] for r in pool],
                            [r["text"] for r in held + seeds], text_key)
        seeds.extend(corrections.values())
    seed_by_key = {}
    for row in seeds:
        key = text_key(row["text"])
        if key in seed_by_key:
            old = seed_by_key[key]
            if old["text"] != row["text"] or old["spans"] != row["spans"]:
                raise ValueError(f"训练集中存在规范化后重复但标注或原文不同的帖子：{row['id']}")
        else:
            seed_by_key[key] = row
    seeds = list(seed_by_key.values())
    if not seeds:
        raise ValueError("请先在 data/train 放入带片段标注的 JSONL。")
    model = fit_model(seeds, [1.0] * len(seeds))
    seen = set(seed_by_key)
    positive, negative = [], []
    for row in read_posts(directory / "unlabeled"):
        key = text_key(row["text"])
        if not key or key in seen:
            continue
        seen.add(key)
        prob = model.predict_proba(char_features(row["text"]))[:, 1]
        spans = spans_above(prob, CHAR_THRESHOLD)
        # 只有片段内每个字都可信时才传递整段，跳过单字噪声。
        if spans and all(end-start >= 2 and prob[start:end].min() >= 0.85 for start, end in spans):
            positive.append((float(prob.max()), dict(row, spans=spans)))
        elif prob.max() <= 0.08:
            negative.append((float(1 - prob.max()), dict(row, spans=[])))
    cap = max(1, sum(bool(row["spans"]) for row in seeds))
    positives = [row for _, row in sorted(positive, key=lambda pair: -pair[0])[:cap]]
    negatives = [row for _, row in sorted(negative, key=lambda pair: -pair[0])[:cap]]
    return seeds, positives, negatives, model


def train(directory: Path = DATA, destination: Path = MODEL) -> dict:
    """保存字符基线，保留旧版片段模型的独立训练入口。"""
    seeds, positives, negatives, model = prepare_training(directory)
    pseudo = positives + negatives
    rows = seeds + pseudo
    if pseudo:
        model = fit_model(rows, [1.0] * len(seeds) + [0.2] * len(pseudo))
    bundle = {"model": model, "seed_count": len(seeds), "pseudo_positive": len(positives),
              "pseudo_negative": len(negatives), "used_keys": {text_key(r["text"]) for r in rows},
              "seen_terms": {r["text"][a:b] for r in rows for a, b in r["spans"]}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "model.joblib"
        joblib.dump(bundle, staged, compress=3)
        staged.replace(destination)
    return bundle


def evaluate(rows: list[dict], predictions: list[dict], bundle: dict) -> dict:
    """只评价有参考标注且未参与训练的独立正文，片段边界要求完全吻合。"""
    seen, hits, proposed, expected = set(), 0, 0, 0
    unseen_hits, unseen_total, covered, correct = 0, 0, 0, 0
    for row, result in zip(rows, predictions, strict=True):
        key = text_key(row["text"])
        if row["spans"] is None or key in seen or key in bundle["used_keys"]:
            continue
        seen.add(key)
        gold, predicted = set(map(tuple, row["spans"])), set(map(tuple, result["spans"]))
        hits += len(gold & predicted)
        expected += len(gold)
        proposed += len(predicted)
        novel = {(a,b) for a,b in gold if row["text"][a:b] not in bundle["seen_terms"]}
        unseen_hits += len(novel & predicted)
        unseen_total += len(novel)
        if result["vote"] != -1:
            covered += 1
            correct += int(result["vote"] == int(bool(gold)))
    return {"n": len(seen), "hits": hits, "proposed": proposed, "expected": expected,
            "unseen_hits": unseen_hits, "unseen_total": unseen_total, "covered": covered, "correct": correct}


if __name__ == "__main__":
    result = train()
    print(f"保存模型 {MODEL}，种子 {result['seed_count']} 条，"
          f"自动正例 {result['pseudo_positive']} 条，自动负例 {result['pseudo_negative']} 条。")
