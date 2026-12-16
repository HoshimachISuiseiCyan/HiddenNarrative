"""使用同一人工测试集比较五个函数的硬投票与连续分数。"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from src.labeling.explicit_training import text_key
from src.labeling.label_aggregator import aggregate_labels
from src.labeling.labeling_functions import DictionaryLF, SAFE
from src.labeling.risk_scoring import fit_dictionary_score, make_risk_scorer
from src.models.traditional_model import split_manual_data


def classify_scores(scores, threshold: float, target: int = 1):
    """阈值与方向统一，满阈值判风险，低于阈值才判非风险。"""
    return scores >= threshold if target == 1 else scores < threshold


def binary_metrics(expected, predicted) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(expected, predicted, average="binary", zero_division=0)
    return {"accuracy": float(accuracy_score(expected, predicted)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1),
            "confusion_matrix": confusion_matrix(expected, predicted, labels=[0, 1]).tolist()}


def compare_labeling_methods(posts, functions: dict, *, test_size: float, seed: int, threshold: float, min_votes: int):
    """保留逐帖结果和每个函数的独立指标，并比较两种融合方法。"""
    train, test = split_manual_data(posts, test_size, seed)
    # 正文相同但上下文不同的帖子也避免跨集。
    train = train[~train["text"].map(text_key).isin(test["text"].map(text_key))]
    if train["label"].nunique() != 2 or test["label"].nunique() != 2:
        raise ValueError("去重划分后训练集和测试集都需要两类人工标签，请补充样本。")
    if not functions or any(function is None for function in functions.values()):
        raise ValueError("请先准备好参与对比的全部标注函数。")

    predictions = test[["id", "label"]].copy()
    directed_votes = pd.DataFrame(index=test.index)
    calibrations = {}
    results = {}
    score_columns = []
    for name, function in functions.items():
        is_dictionary = isinstance(function, DictionaryLF)
        calibration = fit_dictionary_score(function, train) if is_dictionary else None
        if calibration is not None:
            calibrations[name] = calibration
        risk_score = make_risk_scorer(function, calibration)
        hard = np.array([function.hard_vote(row.text, row.context) for row in test.itertuples()])
        scores = np.array([risk_score(row.text, row.context) for row in test.itertuples()])
        target = SAFE if is_dictionary and function.vote == SAFE else 1
        predictions[f"{name}_hard"] = hard
        predictions[f"{name}_score"] = scores
        score_columns.append(f"{name}_score")
        # 安全函数触发也是 1，融合时才按其方向转换成非风险票。
        directed_votes[name] = np.where(hard == 1, target, -1)
        expected = test["label"].eq(target)
        target_scores = 1 - scores if target == SAFE else scores
        results[name] = {"target": target, "hard_coverage": float((hard == 1).mean()),
                         "hard": binary_metrics(expected, hard == 1),
                         "score": {**binary_metrics(expected, classify_scores(scores, threshold, target)),
                                   "roc_auc": float(roc_auc_score(expected, target_scores)),
                                   "brier": float(brier_score_loss(expected, target_scores)),
                                   "varies_on_training": calibration["has_signal"] if calibration else None}}

    hard_combined = aggregate_labels(directed_votes, list(functions), min_votes)["weak_label"]
    fused_score = predictions[score_columns].mean(axis=1)
    predictions["hard_combined"] = hard_combined
    predictions["mean_risk_score"] = fused_score
    predictions["score_combined"] = classify_scores(fused_score, threshold).astype(int)
    expected = test["label"].eq(1)
    active = hard_combined.ne(-1)
    report = {"train_n": len(train), "test_n": len(test), "test_ids": test["id"].astype(str).tolist(),
              "seed": seed, "test_size": test_size, "threshold": threshold, "hard_min_votes": min_votes,
              "demo_data": bool("source" in posts and posts["source"].eq("demo_only").any()),
              "functions": results,
              "combined": {"hard_coverage": float(active.mean()),
                           "hard": binary_metrics(expected, hard_combined.eq(1)),
                           "score": {**binary_metrics(expected, predictions["score_combined"].eq(1)),
                                     "roc_auc": float(roc_auc_score(expected, fused_score)),
                                     "brier": float(brier_score_loss(expected, fused_score))},
                           "covered_only": {"n": int(active.sum()),
                                            "hard": binary_metrics(expected[active], hard_combined[active].eq(1)),
                                            "score": binary_metrics(expected[active], predictions.loc[active, "score_combined"].eq(1))}
                           if active.any() else {"n": 0}}}
    return report, predictions, calibrations
