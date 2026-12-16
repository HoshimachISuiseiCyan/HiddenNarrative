"""风险词函数的数据映射、独立验证与可选伪标签训练。"""

import json
from pathlib import Path
from unicodedata import category

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_curve, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from .explicit_model import fit_explicit_model, normalize_explicit_text


def text_key(text: str) -> str:
    """去重时忽略大小写、全半角、空白和标点差异。"""
    return "".join(char for char in normalize_explicit_text(text)
                   if not char.isspace() and not category(char).startswith("P"))


def load_explicit_splits(cold_dir: Path, toxi_dir: Path, seed: int):
    """保留原版测试文件，给没有开发集的 ToxiCN-MM 单独划分验证样本。"""
    cold_parts = []
    for split in ("train", "dev", "test"):
        frame = pd.read_csv(cold_dir / f"{split}.csv", usecols=["TEXT", "label"], keep_default_na=False)
        cold_parts.append(frame.rename(columns={"TEXT": "text"}).assign(source="COLD", split=split))

    toxi_parts = []
    for split in ("train", "test"):
        rows = json.loads((toxi_dir / f"{split}_data_discription_2.0.json").read_text(encoding="utf-8-sig"))
        # 正例必须有 text_modal=1。排除仅由图片或图文组合判定有害的样本。
        items = [{"text": row["text"], "label": row["label"]} for row in rows
                 if row["label"] == 0 or (row["label"] == 1 and row["text_modal"] == 1)]
        toxi_parts.append(pd.DataFrame(items).assign(source="ToxiCN-MM", split=split))

    frame = pd.concat(cold_parts + toxi_parts, ignore_index=True)
    frame = frame[frame["text"].map(lambda value: isinstance(value, str)) & frame["label"].isin([0, 1])].copy()
    frame["text"] = frame["text"].map(normalize_explicit_text)
    frame["key"] = frame["text"].map(text_key)
    frame = frame[frame["key"].ne("")]
    # 测试集优先保留，验证和训练都排除与其重复的正文。训练集内部冲突标签全部丢弃。
    test = frame[frame["split"].eq("test")].drop_duplicates(["source", "key"])
    remaining = frame[~frame["key"].isin(test["key"])].copy()
    conflicts = remaining.groupby("key")["label"].transform("nunique").gt(1)
    remaining = remaining[~conflicts]
    cold_dev = remaining[remaining["split"].eq("dev")].drop_duplicates("key")
    remaining = remaining[remaining["split"].eq("train") & ~remaining["key"].isin(cold_dev["key"])]
    toxi = remaining[remaining["source"].eq("ToxiCN-MM")].drop_duplicates("key")
    _, toxi_dev = train_test_split(toxi, test_size=0.15, random_state=seed, stratify=toxi["label"])
    dev = pd.concat([cold_dev, toxi_dev], ignore_index=True)
    train = remaining[~remaining["key"].isin(dev["key"])].drop_duplicates("key")
    return train, dev, test


def select_threshold(labels, scores) -> float:
    """在验证集选阈值。优先选择精确率达到 80% 的最高 F1。"""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-10)
    coverage = recall * int(np.sum(labels)) / np.maximum(precision, 1e-10)
    enough_votes = (thresholds >= 0.5) & (coverage >= min(30, len(labels) * 0.05))
    eligible = enough_votes & (precision >= 0.8)
    if not eligible.any():
        eligible = enough_votes
    return float(thresholds[np.argmax(np.where(eligible, f1, -1))]) if eligible.any() else 0.5


def score_posts(model, texts) -> np.ndarray:
    """有正向字符证据才允许投风险票，批量评估与线上投票使用同一条件。"""
    vectorizer, classifier = model[0], model[-1]
    features = vectorizer.transform(texts)
    scores = classifier.predict_proba(features)[:, 1]
    evidence = classifier.coef_[0] * model.span_evidence_
    has_positive_feature = np.asarray((features.multiply(evidence) > 0).sum(axis=1)).ravel() > 0
    return np.where(has_positive_feature, scores, 0.0)


def evaluate_explicit(model, frame: pd.DataFrame, threshold: float) -> dict:
    """逐数据源报告整帖指标。二分类评价时，弃权计作未报风险。"""
    result = {}
    for source, part in frame.groupby("source"):
        predicted = score_posts(model, part["text"]) >= threshold
        labels = part["label"]
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, average="binary", zero_division=0)
        result[source] = {"n": len(part), "accuracy": round(float(accuracy_score(labels, predicted)), 4),
                          "precision": round(float(precision), 4), "recall": round(float(recall), 4),
                          "f1": round(float(f1), 4), "coverage": round(float(predicted.mean()), 4),
                          "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist()}
    return result


def train_with_pseudo_labels(model, train, dev, test, unlabeled, manual, seed: int):
    """只接受高置信度伪标签，降权重训一轮，并用独立验证集决定是否采用。"""
    blocked = set(train["key"]) | set(dev["key"]) | set(test["key"])
    if manual is not None:
        blocked.update(manual["text"].map(text_key))
        unlabeled = unlabeled[~unlabeled["id"].isin(manual["id"])]
    if "source" in unlabeled:
        unlabeled = unlabeled[unlabeled["source"].ne("demo_only")]
    candidates = unlabeled.assign(key=unlabeled["text"].map(text_key))
    candidates = candidates[~candidates["key"].isin(blocked | {""})].drop_duplicates("key")
    info = {"candidates": len(candidates), "positive": 0, "negative": 0, "accepted": False}
    if candidates.empty:
        return model, info
    texts = candidates["text"].map(normalize_explicit_text)
    features = model[0].transform(texts)
    scores = model[-1].predict_proba(features)[:, 1]
    chosen = (score_posts(model, texts) >= 0.95) | ((scores <= 0.05) & (features.getnnz(axis=1) > 0))
    labels = (scores[chosen] >= 0.95).astype(int)
    info.update(positive=int(labels.sum()), negative=int((labels == 0).sum()))
    if not len(labels):
        return model, info
    challenger = fit_explicit_model(pd.concat([train["text"], texts[chosen]]),
                                    np.r_[train["label"], labels], seed,
                                    np.r_[np.ones(len(train)), np.full(len(labels), 0.25)])
    baseline = evaluate_explicit(model, dev, select_threshold(dev["label"], score_posts(model, dev["text"])))
    updated = evaluate_explicit(challenger, dev, select_threshold(dev["label"], score_posts(challenger, dev["text"])))
    gains = [updated[source]["f1"] - baseline[source]["f1"] for source in baseline]
    # 验证集平均 F1 有提升且单个来源下降不超过 1 个百分点才替换。
    info.update(baseline_validation=baseline, challenger_validation=updated,
                accepted=bool(np.mean(gains) > 0 and min(gains) >= -0.01))
    return (challenger if info["accepted"] else model), info
