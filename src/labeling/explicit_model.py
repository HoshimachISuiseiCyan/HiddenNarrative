"""可独立训练的风险词标注函数，使用整帖标签定位候选片段。"""

from pathlib import Path
from unicodedata import normalize

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.data.data_processor import normalize_text
from .labeling_functions import ABSTAIN, RISK


def normalize_explicit_text(text: str) -> str:
    """统一全角、半角与大小写，保留空格和符号供模型使用。"""
    return normalize_text(normalize("NFKC", text).casefold())


def fit_explicit_model(texts, labels, seed: int, sample_weight=None):
    """从帖子级标签学习 1–5 字符的组合，允许重叠片段共同影响同一条预测。"""
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=2, max_features=180_000,
                        lowercase=False, sublinear_tf=True),
        LogisticRegression(C=4, max_iter=400, random_state=seed),
    )
    vectorizer, classifier = model[0], model[-1]
    features = vectorizer.fit_transform(texts)
    classifier.fit(features, labels, sample_weight=sample_weight)
    # 学习每个字符片段在哪一类文本中出现。给罕见片段加少量平滑，减少偶然命中。
    presence = features.astype(bool).astype(float)
    weights = np.ones(len(labels)) if sample_weight is None else np.asarray(sample_weight)
    count = np.asarray(presence.T @ weights).ravel()
    risk_count = np.asarray(presence.T @ (weights * np.asarray(labels))).ravel()
    eligible = np.array([piece == piece.strip() and any(char.isalnum() for char in piece)
                         for piece in vectorizer.get_feature_names_out()])
    # 要求候选片段主要出现在风险帖中，过滤「你」一类只靠整帖相关性抬分的词。
    model.span_evidence_ = ((risk_count + 0.5) / (count + 1) >= 0.72) & eligible
    return model


class ExplicitRiskLF:
    """每次仅加载自己的模型，统一投票接口仍为 lf(text, context)。"""

    def __init__(self, model, threshold: float, report: dict | None = None) -> None:
        self.model = model
        self.threshold = threshold
        self.report = report or {}

    @classmethod
    def load(cls, path: Path) -> "ExplicitRiskLF":
        """只加载本项目训练生成的可信 checkpoint。"""
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or bundle.get("lf_name") != "lf_explicit" or bundle.get("version") != 2:
            raise ValueError("风险词模型格式不兼容，请运行 train_explicit_lf.py 重新训练。")
        return cls(bundle["model"], bundle["threshold"], bundle.get("report"))

    def __call__(self, text: str, context: str = "") -> int:
        return self.hard_vote(text, context)

    def hard_vote(self, text: str, context: str = "") -> int:
        # 这条规则只检查正文。低分表示证据不足，交给其他标注函数投票。
        return self._score(text)[0]

    def risk_score(self, text: str, context: str = "") -> float:
        """输出阈值之前的模型分数，包括模型没有投票的样本。"""
        return float(self.model.predict_proba([normalize_explicit_text(text)])[0, 1])

    def _score(self, text: str):
        value = normalize_explicit_text(text)
        if not value:
            return ABSTAIN, None, value, {}
        vectorizer, classifier = self.model.steps[0][1], self.model.steps[-1][1]
        features = vectorizer.transform([value])
        probability = float(classifier.predict_proba(features)[0, 1])
        # w × TF-IDF 是字符组合对线性模型风险分数的贡献。
        contributions = features.data * classifier.coef_[0, features.indices]
        supported = self.model.span_evidence_[features.indices] & (contributions > 0)
        weights = dict(zip(features.indices[supported], contributions[supported], strict=True))
        vote = RISK if probability >= self.threshold and weights else ABSTAIN
        return vote, probability, value, weights

    def explain(self, text: str, context: str = "") -> dict:
        """返回分数和最强的原文片段，位置按标准化正文计算。"""
        vote, probability, value, weights = self._score(text)
        vocabulary = self.model[0].vocabulary_
        candidates = []
        if vote == RISK:
            for start in range(len(value)):
                for end in range(start + 1, min(start + 5, len(value)) + 1):
                    piece = value[start:end]
                    weight = weights.get(vocabulary.get(piece), 0.0)
                    if weight > 0:
                        candidates.append((float(weight), start, end))
        spans = []
        for weight, start, end in sorted(candidates, reverse=True):
            if any(start < span["end"] and end > span["start"] for span in spans):
                continue
            spans.append({"text": value[start:end], "start": start, "end": end, "contribution": round(weight, 4)})
            if len(spans) == 3:
                break
        return {"vote": vote, "score": probability, "threshold": self.threshold, "text": value, "spans": spans}
