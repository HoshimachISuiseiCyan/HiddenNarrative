"""只用已有五票生成的弱标签训练正文分类器。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from src.data.data_processor import normalize_text
from src.labeling.explicit_training import text_key
from src.labeling.fusion.majority import aggregate_labels
from src.models.vote_classifier import VOTE_COLUMNS, load_vote_classifier
from src.utils import resolve_project_path


SHARED_COLUMNS = ["id", "text", "source", *VOTE_COLUMNS]


def read_voted_posts(config: dict, input_path: Path | None) -> tuple[pd.DataFrame, str]:
    """只取正文、五票和来源信息，不将人工标签传入训练流程。"""
    if input_path is None:
        snapshot = load_vote_classifier(config)
        name = f"共享投票快照 · {snapshot['data_origin']}"
        return snapshot["dataset"][["split", *SHARED_COLUMNS]].copy(), name

    posts = pd.read_csv(input_path, usecols=lambda column: column in SHARED_COLUMNS,
                        dtype={"id": str, "text": str}, keep_default_na=False)
    if "source" not in posts:
        posts["source"] = input_path.name
    posts["source"] = posts["source"].fillna("").astype(str).str.strip().replace("", input_path.name)
    return posts, str(input_path)


def prepare_weak_dataset(posts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """复用多数投票。共享快照保留划分，普通批量 CSV 按弱标签留出测试集。"""
    missing = set(SHARED_COLUMNS) - set(posts.columns)
    if missing:
        raise ValueError(f"已有投票数据缺少列：{', '.join(sorted(missing))}")
    for name in VOTE_COLUMNS:
        if not posts[name].isin([-1, 0, 1]).all():
            raise ValueError(f"{name} 的票必须是整数 -1、0 或 1。")

    columns = [*SHARED_COLUMNS, "split"] if "split" in posts else SHARED_COLUMNS
    rows = posts[columns].copy()
    rows["_key"] = rows["text"].fillna("").map(text_key)
    rows = rows[rows["_key"].ne("")]
    if rows.empty:
        raise ValueError("没有可用于训练的帖子。")
    if "split" in rows:
        # 优先保留测试帖，避免相同正文进入两边。
        rows = rows.sort_values("split", kind="stable")
    rows = rows.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)
    rows = aggregate_labels(rows, VOTE_COLUMNS, config["labeling"]["min_votes"])
    if "split" not in rows:
        valid = rows[rows["weak_label"].isin([0, 1])]
        if valid["weak_label"].nunique() < 2:
            raise ValueError("批量投票数据需要同时有弱标签 0 和 1。请补充有效帖子，或选择共享投票快照。")
        try:
            train, test = train_test_split(
                valid.index, test_size=config["training"]["test_size"], stratify=valid["weak_label"],
                random_state=config["random_seed"],
            )
        except ValueError as error:
            raise ValueError("有效弱标签样本太少，无法按类别划分。请补充样本或使用共享投票快照。") from error
        rows["split"] = "excluded"
        rows.loc[train, "split"] = "train"
        rows.loc[test, "split"] = "test"
    return rows


def checkpoint_path(config: dict) -> Path:
    return resolve_project_path(config["weak_classifier"]["checkpoint_path"])


def load_weak_classifier(config: dict) -> dict:
    path = checkpoint_path(config)
    if not path.is_file():
        raise FileNotFoundError("无人工标注版还没有训练结果。")
    return joblib.load(path)


def train_weak_classifier(config: dict, input_path: Path | None = None) -> dict:
    """功能模块独立保存模型与训练记录，输入数据由两个版本共用。"""
    posts, origin = read_voted_posts(config, input_path)
    dataset = prepare_weak_dataset(posts, config)
    valid = dataset["weak_label"].isin([0, 1])
    training = dataset[valid & dataset["split"].eq("train")]
    test = dataset[dataset["split"].eq("test")]
    if training["weak_label"].nunique() < 2:
        raise ValueError("训练集需要同时包含弱标签 0 和 1。请补充有效投票样本。")
    tfidf = config["tfidf"]
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=tuple(tfidf["ngram_range"]),
                        max_features=tfidf["max_features"]),
        LogisticRegression(class_weight="balanced", max_iter=config["model"]["max_iter"],
                           random_state=config["random_seed"]),
    )
    model.fit(training["text"].map(normalize_text), training["weak_label"])

    # 仅在留出的有效弱标签上统计一致率。弃权帖仍可展示模型预测。
    dataset["prediction"] = pd.Series(pd.NA, index=dataset.index, dtype="Int8")
    if not test.empty:
        dataset.loc[test.index, "prediction"] = model.predict(test["text"].map(normalize_text))
    covered_test = dataset[valid & dataset["split"].eq("test")]
    agreement = (
        float(covered_test["prediction"].eq(covered_test["weak_label"]).mean())
        if not covered_test.empty else None
    )
    report = {
        "training_count": len(training),
        "train_safe": int(training["weak_label"].eq(0).sum()),
        "train_risk": int(training["weak_label"].eq(1).sum()),
        "train_abstentions": int((~valid & dataset["split"].isin(["train", "excluded"])).sum()),
        "test_count": len(test), "test_with_label": len(covered_test), "weak_agreement": agreement,
    }
    bundle = {"model": model, "dataset": dataset, "report": report, "origin": origin}
    path = checkpoint_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        temp_path = Path(temporary) / path.name
        joblib.dump(bundle, temp_path, compress=3)
        temp_path.replace(path)
    return bundle


def predict_text(bundle: dict, text: str) -> int:
    return int(bundle["model"].predict([normalize_text(text)])[0])
