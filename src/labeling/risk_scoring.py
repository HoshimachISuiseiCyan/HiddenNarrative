"""独立的连续分数法。词典命中证据只在人工训练集上拟合。"""

from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.utils import resolve_project_path

from .labeling_functions import DictionaryLF


def score_settings(config: dict) -> tuple[float, Path]:
    settings = config["labeling"].get("score_method", {})
    threshold = float(settings.get("threshold", 0.5))
    if not 0 < threshold < 1:
        raise ValueError("分数法阈值必须在 0 和 1 之间。")
    directory = resolve_project_path(settings.get("directory", "results/lf_comparison"))
    return threshold, directory


def dictionary_signature(function: DictionaryLF) -> str:
    """词典变化后旧分数权重需要重新拟合。"""
    encoded = json.dumps({"conditions": function.conditions, "vote": function.vote}, ensure_ascii=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def fit_dictionary_score(function: DictionaryLF, train_posts) -> dict:
    """每个词典函数单独拟合一个小型逻辑回归，只输入本函数的命中证据。"""
    counts = [function.evidence_counts(row.text, row.context) for row in train_posts.itertuples()]
    model = LogisticRegression().fit(np.log1p(counts), train_posts["label"].astype(int))
    return {"signature": dictionary_signature(function), "weights": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]), "has_signal": bool(np.any(np.ptp(counts, axis=0) > 0))}


def make_risk_scorer(function, calibration: dict | None = None):
    """构建独立分数方法。分数方向统一为 1 更偏风险。"""
    if not isinstance(function, DictionaryLF):
        return function.risk_score
    if calibration is None or calibration.get("signature") != dictionary_signature(function):
        return None

    def risk_score(text: str, context: str = "") -> float:
        counts = function.evidence_counts(text, context)
        logit = calibration["intercept"] + sum(weight * math.log1p(count) for weight, count in
                                               zip(calibration["weights"], counts, strict=True))
        return 1 / (1 + math.exp(-max(-700, min(700, logit))))

    return risk_score


def load_score_calibrations(config: dict) -> dict:
    """读取最近一次对比实验保存的各函数分数权重。"""
    _, directory = score_settings(config)
    path = directory / "active.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
