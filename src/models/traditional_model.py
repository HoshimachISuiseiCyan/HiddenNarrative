"""第一版 TF-IDF + Logistic Regression 的训练数据准备与训练逻辑。"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.features import CharTfidfVectorizer


@dataclass
class TrainingResult:
    """训练结果：模型组件、人工测试集及可写入元信息的训练统计。"""

    vectorizer: CharTfidfVectorizer
    classifier: LogisticRegression
    test_posts: pd.DataFrame
    metadata: dict[str, object]


def _content_key(posts: pd.DataFrame) -> pd.Series:
    """使用正文与上下文创建精确去重键，防止同帖跨训练集与测试集。"""
    return posts["text"].astype(str) + "\n[context]\n" + posts["context"].astype(str)


def _remove_duplicate_manual_posts(posts: pd.DataFrame) -> pd.DataFrame:
    """人工数据中的相同文本只保留一条；若标签冲突则停止并提示修正。"""
    result = posts.copy()
    result["_content_key"] = _content_key(result)
    conflicting = result.groupby("_content_key")["label"].nunique()
    if (conflicting > 1).any():
        raise ValueError("人工标注数据中存在内容相同但标签不同的记录，请先人工核对。")
    duplicated_count = int(result.duplicated("_content_key", keep="first").sum())
    if duplicated_count:
        warnings.warn(f"人工标注数据存在 {duplicated_count} 条重复文本，已只保留第一条。", UserWarning, stacklevel=2)
        result = result.drop_duplicates("_content_key", keep="first")
    return result.drop(columns="_content_key").reset_index(drop=True)


def split_manual_data(manual_posts: pd.DataFrame, test_size: float, random_seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """仅划分人工标注数据；测试集绝不参与弱标签训练或模型拟合。"""
    if not 0 < test_size < 1:
        raise ValueError("test_size 必须在 0 和 1 之间。")
    required_columns = {"id", "text", "context", "label"}
    if not required_columns.issubset(manual_posts.columns):
        raise ValueError("人工训练数据需要 id、text、context、label 字段。")

    posts = _remove_duplicate_manual_posts(manual_posts)
    label_counts = posts["label"].value_counts()
    if set(label_counts.index) != {0, 1}:
        raise ValueError("人工标注训练数据必须同时包含标签 0 和 1。")
    if label_counts.min() < 2:
        raise ValueError("每个类别至少需要 2 条人工标注数据，才能划分训练集和测试集。")
    test_count = math.ceil(len(posts) * test_size)
    if min(test_count, len(posts) - test_count) < 2:
        raise ValueError("当前数据量不足以让训练集和测试集都包含两个类别；请增加人工标注数据或调整 test_size。")

    train_posts, test_posts = train_test_split(
        posts,
        test_size=test_size,
        random_state=random_seed,
        stratify=posts["label"],
    )
    return train_posts.reset_index(drop=True), test_posts.reset_index(drop=True)


def prepare_weak_training_data(weak_posts: pd.DataFrame, test_posts: pd.DataFrame, manual_posts: pd.DataFrame) -> pd.DataFrame:
    """过滤弱标签弃权项及与人工数据重叠内容，尤其确保不接触人工测试集。"""
    if weak_posts.empty:
        return pd.DataFrame(columns=["id", "text", "context", "label"])
    if "weak_label" not in weak_posts.columns:
        raise ValueError("弱标签数据缺少 weak_label 列，请先运行 generate_weak_labels.py。")

    result = weak_posts.copy()
    result = result[result["weak_label"].isin([0, 1])].copy()
    result["label"] = result["weak_label"].astype(int)
    result["_content_key"] = _content_key(result)
    blocked_ids = set(test_posts["id"].astype(str)) | set(manual_posts["id"].astype(str))
    blocked_contents = set(_content_key(test_posts)) | set(_content_key(manual_posts))
    before_count = len(result)
    result = result[~result["id"].astype(str).isin(blocked_ids) & ~result["_content_key"].isin(blocked_contents)]
    removed_count = before_count - len(result)
    if removed_count:
        warnings.warn(f"已移除 {removed_count} 条与人工数据重叠的弱标签记录，避免数据泄漏。", UserWarning, stacklevel=2)
    return result[["id", "text", "context", "label"]].drop_duplicates().reset_index(drop=True)


def train_traditional_model(
    manual_posts: pd.DataFrame,
    *,
    weak_posts: pd.DataFrame | None = None,
    test_size: float = 0.25,
    random_seed: int = 42,
    ngram_range: tuple[int, int] = (2, 5),
    max_features: int = 50000,
    max_iter: int = 1000,
    class_weight: str | None = "balanced",
) -> TrainingResult:
    """训练第一版传统模型，并保留只来自人工标注数据的测试集。"""
    manual_train, manual_test = split_manual_data(manual_posts, test_size, random_seed)
    weak_train = prepare_weak_training_data(weak_posts, manual_test, manual_posts) if weak_posts is not None else pd.DataFrame()
    train_posts = pd.concat([manual_train, weak_train], ignore_index=True)

    if set(train_posts["label"].unique()) != {0, 1}:
        raise ValueError("最终训练集必须同时包含标签 0 和 1。")

    vectorizer = CharTfidfVectorizer(ngram_range=ngram_range, max_features=max_features)
    train_features = vectorizer.fit_transform(train_posts["text"], train_posts["context"])
    classifier = LogisticRegression(max_iter=max_iter, class_weight=class_weight, random_state=random_seed)
    classifier.fit(train_features, train_posts["label"])

    metadata: dict[str, object] = {
        "feature_type": "char_tfidf",
        "classifier_type": "logistic_regression",
        "ngram_range": list(ngram_range),
        "max_features": max_features,
        "max_iter": max_iter,
        "class_weight": class_weight,
        "random_seed": random_seed,
        "manual_train_count": len(manual_train),
        "weak_train_count": len(weak_train),
        "manual_test_count": len(manual_test),
        # 保存测试集 ID，后续 evaluate.py 会据此只评价同一份人工测试集。
        "test_ids": manual_test["id"].astype(str).tolist(),
    }
    return TrainingResult(vectorizer=vectorizer, classifier=classifier, test_posts=manual_test, metadata=metadata)
