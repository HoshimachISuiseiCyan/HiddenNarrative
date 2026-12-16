"""二分类指标计算与结果保存。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def evaluate_binary_classifier(
    vectorizer: object,
    classifier: object,
    test_posts: pd.DataFrame,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """只对人工测试集计算 Accuracy、Precision、Recall、F1 和混淆矩阵。"""
    if not 0 < threshold < 1:
        raise ValueError("分类阈值必须在 0 和 1 之间。")
    if test_posts.empty:
        raise ValueError("测试集为空，无法评价模型。")
    features = vectorizer.transform(test_posts["text"], test_posts["context"])
    probabilities = classifier.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return {**evaluate_predictions(test_posts["label"], predictions), "threshold": threshold}


def evaluate_predictions(labels, predictions) -> dict[str, Any]:
    """计算二分类指标。混淆矩阵行是真实标签，列是模型预测。"""
    labels = labels.astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "test_sample_count": len(labels),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def save_metrics(metrics: dict[str, Any], output_path: str | Path) -> None:
    """将指标以 UTF-8 JSON 保存，避免覆盖模型文件。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
