"""共用训练与投票流程，模型和数据分别存放在各函数的目录。"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from src.data.data_processor import normalize_text
from src.labeling.explicit_training import text_key
from src.labeling.labeling_functions import ABSTAIN
from src.utils import resolve_project_path


@dataclass(frozen=True)
class FunctionSpec:
    """一个函数的数据来源、投票方向和目录。"""

    name: str
    title: str
    description: str
    directory: Path
    positive_vote: int
    prepare: Callable[[int], tuple[pd.DataFrame, pd.DataFrame]]
    threshold: float = 0.60

    @property
    def checkpoint(self) -> Path:
        return self.directory / "model.joblib"


class LearnedFunction:
    """只在自身负责的线索达到阈值时投票，其余情况弃权。"""

    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.threshold = bundle["threshold"]
        self.positive_vote = bundle["positive_vote"]
        self.report = bundle["report"]
        self.version = bundle.get("version")
        self.seen_keys = bundle.get("seen_keys", set())

    def vote_many(self, texts: Sequence[str]) -> np.ndarray:
        normalized = [normalize_text(text) for text in texts]
        if not normalized:
            return np.empty(0, dtype="int8")
        features = self.model[0].transform(normalized)
        probabilities = self.model[-1].predict_proba(features)[:, 1]
        covered = (features.getnnz(axis=1) > 0) & (probabilities >= self.threshold)
        return np.where(covered, self.positive_vote, ABSTAIN).astype("int8")

    def __call__(self, text: str) -> int:
        return int(self.vote_many([text])[0])


def deduplicate(frame: pd.DataFrame, label_column: str) -> pd.DataFrame:
    """清理空正文、相同正文与标签冲突的副本。"""
    result = frame.copy()
    result["text"] = result["text"].map(normalize_text)
    result["key"] = result["text"].map(text_key)
    result = result[result["key"].ne("")]
    consistent = result.groupby("key")[label_column].transform("nunique").eq(1)
    return result[consistent].drop_duplicates("key")


def cold_fine_grained(target: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """将 COLD 有细分类标注的样本重新分为内部训练集与测试集。"""
    path = resolve_project_path("数据集/COLDataset-main/COLDataset/test.csv")
    rows = pd.read_csv(path, usecols=["TEXT", "fine-grained-label"]).rename(
        columns={"TEXT": "text", "fine-grained-label": "category"}
    )
    rows = deduplicate(rows, "category").drop(columns="key")
    rows = rows.assign(label=rows["category"].eq(target).astype(int), source="COLD")
    train, test = train_test_split(rows, test_size=0.25, stratify=rows["category"], random_state=seed)
    return train, test


def read_examples(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False, dtype={"text": str, "pair_id": str})
    if not {"text", "label"}.issubset(frame.columns) or not frame["label"].isin([0, 1]).all():
        raise ValueError(f"{path} 必须有 text,label 两列，label 只能为 0 或 1。")
    return deduplicate(frame, "label")


def train_function(spec: FunctionSpec, seed: int) -> dict:
    """首次导入原始数据。已有 CSV 时，使用目录内的文件重新训练。"""
    directory = spec.directory / "data"
    train_path, test_path = directory / "train.csv", directory / "test.csv"
    if not train_path.exists() and not test_path.exists():
        train, test = spec.prepare(seed)
        directory.mkdir(parents=True, exist_ok=True)
        for frame, path in ((train, train_path), (test, test_path)):
            frame.to_csv(path, index=False, encoding="utf-8-sig")
    elif not train_path.is_file() or not test_path.is_file():
        raise ValueError(f"请同时准备 {train_path} 和 {test_path}。")

    train, test = read_examples(train_path), read_examples(test_path)
    # 保存本次使用的正文及变体家族，供最终分类器划分时排除。
    seen_keys = set(train["key"]) | set(test["key"])
    for frame in (train, test):
        if "pair_id" in frame:
            seen_keys.update(frame.loc[frame["pair_id"].ne(""), "pair_id"])
    # 规范化后相同的正文优先保留在测试集。同一原文的变体也不能跨集合。
    train = train[~train["key"].isin(test["key"])]
    if "pair_id" in train and "pair_id" in test:
        test_pairs = test.loc[test["pair_id"].ne(""), "pair_id"]
        train = train[~train["pair_id"].isin(test_pairs)]
    for title, frame in (("训练集", train), ("测试集", test)):
        if frame["label"].nunique() != 2:
            raise ValueError(f"{spec.title}的{title}清洗后须同时有正例和负例。")

    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), max_features=50000, sublinear_tf=True),
        LogisticRegression(solver="liblinear", class_weight="balanced", random_state=seed),
    )
    model.fit(train["text"], train["label"])
    bundle = {"name": spec.name, "model": model, "threshold": spec.threshold,
              "positive_vote": spec.positive_vote, "report": {}}
    votes = LearnedFunction(bundle).vote_many(test["text"].tolist())
    triggered = votes == spec.positive_vote
    precision, recall, f1, _ = precision_recall_fscore_support(
        test["label"], triggered, average="binary", zero_division=0
    )
    report = {
        "description": spec.description,
        "train_n": len(train), "train_positive_n": int(train["label"].sum()),
        "test_n": len(test), "test_positive_n": int(test["label"].sum()),
        "voted_n": int(triggered.sum()), "precision": round(float(precision), 4),
        "recall": round(float(recall), 4), "f1": round(float(f1), 4),
    }
    bundle.update(report=report, version=uuid4().hex, seen_keys=seen_keys)
    # 模型完整写入后再替换，避免网页读取到半个模型。
    with TemporaryDirectory(dir=spec.directory) as temporary:
        directory = Path(temporary)
        joblib.dump(bundle, directory / "model.joblib")
        (directory / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        test.drop(columns="key").assign(vote=votes).to_csv(
            directory / "test_predictions.csv", index=False, encoding="utf-8-sig"
        )
        for name in ("report.json", "test_predictions.csv", "model.joblib"):
            (directory / name).replace(spec.directory / name)
    return report
