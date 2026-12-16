"""用五张离散票训练有监督的最终分类器。"""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import load_posts_csv
from src.evaluation import save_metrics
from src.labeling.explicit_training import text_key
from src.labeling.learned_functions import FUNCTIONS, function_versions, load_functions, vote_posts
from src.utils import resolve_project_path


VOTE_COLUMNS = list(FUNCTIONS)


def output_directory(config: dict) -> Path:
    return resolve_project_path(config["final_classifier"]["directory"])


def clean_labeled_posts(posts: pd.DataFrame, excluded: set[str]) -> pd.DataFrame:
    """按正文去重，剔除冲突标签和已用于五个函数的样本。正文保留供查看。"""
    keys = posts["text"].map(text_key)
    posts = posts.assign(_key=keys)
    posts = posts[posts["_key"].ne("") & ~posts["_key"].isin(excluded)]
    consistent = posts.groupby("_key")["label"].transform("nunique").eq(1)
    # 默认 COLD 按测试、训练顺序拼接，重复样本优先保留在测试集。
    return posts[consistent].drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)


def load_training_posts(config: dict, manual_path: Path | None, excluded: set[str]) -> tuple[pd.DataFrame, int]:
    """COLD 按源文件划分。自有标注清洗后按标签分层留出测试集。"""
    if manual_path is None:
        cold_dir = resolve_project_path(config["final_classifier"]["cold_dir"])
        parts = []
        for filename, split in (("dev.csv", "test"), ("train.csv", "train")):
            posts = pd.read_csv(cold_dir / filename, usecols=["TEXT", "label"], keep_default_na=False)
            parts.append(posts.rename(columns={"TEXT": "text"}).assign(
                id=[f"COLD-{Path(filename).stem}-{n}" for n in range(1, len(posts) + 1)],
                source=f"COLD / {filename}", split=split,
            ))
        candidates = pd.concat(parts, ignore_index=True)
        posts = clean_labeled_posts(candidates, excluded)
    else:
        candidates = load_posts_csv(manual_path, require_label=True, preserve_text=True)
        if "source" not in candidates:
            candidates["source"] = manual_path.name
        candidates["source"] = candidates["source"].fillna("").astype(str).str.strip().replace("", manual_path.name)
        posts = clean_labeled_posts(candidates, excluded)
        try:
            train, test = train_test_split(
                posts, test_size=config["training"]["test_size"], stratify=posts["label"],
                random_state=config["random_seed"],
            )
        except ValueError as error:
            raise ValueError("过滤后无法分层划分人工标注数据，请补充风险和非风险样本。") from error
        posts = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)

    for split in ("train", "test"):
        if set(posts.loc[posts["split"].eq(split), "label"]) != {0, 1}:
            raise ValueError(f"{split} 集需要同时包含风险和非风险人工标签。")
    return posts[["id", "text", "label", "source", "split"]], len(candidates) - len(posts)


def predict_votes(bundle: dict, voted_posts: pd.DataFrame):
    """只选取五列整数票。原文、人工标签和来源用于展示。"""
    return bundle["classifier"].predict(voted_posts[VOTE_COLUMNS])


def evaluate_vote_classifier(bundle: dict) -> dict:
    """在训练时保存的人工测试数据上评价。"""
    dataset = bundle["dataset"]
    test = dataset[dataset["split"].eq("test")]
    predictions = predict_votes(bundle, test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test["label"], predictions, average="binary", zero_division=0
    )
    return {
        "train_sample_count": int(dataset["split"].eq("train").sum()),
        "test_sample_count": len(test),
        "accuracy": round(float(accuracy_score(test["label"], predictions)), 4),
        "precision": round(float(precision), 4), "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": confusion_matrix(test["label"], predictions, labels=[0, 1]).tolist(),
    }


def publish_posts_csv(temporary: Path, directory: Path) -> str:
    """尽量保留固定文件名。Windows 下旧 CSV 被占用时写入另一份。"""
    destination = directory / "posts.csv"
    try:
        temporary.replace(destination)
    except PermissionError:
        if not destination.exists():
            raise
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = directory / f"posts_{timestamp}_{uuid4().hex[:8]}.csv"
        temporary.replace(destination)
    return destination.name


def train_vote_classifier(config: dict, manual_path: Path | None) -> dict:
    """先冻结五个函数，再让逻辑回归学习票型与人工标签的关系。"""
    functions = load_functions()
    versions = function_versions(functions)
    if not all(versions.values()):
        raise ValueError("请先运行 python scripts/train_labeling_functions.py --if-missing 更新五个函数的训练记录。")
    excluded = set().union(*(function.seen_keys for function in functions.values()))
    posts, removed = load_training_posts(config, manual_path, excluded)
    dataset = vote_posts(posts, functions)[["id", "text", *VOTE_COLUMNS, "label", "source", "split"]]
    training = dataset[dataset["split"].eq("train")]
    classifier = make_pipeline(
        # 票是类别，独热编码保留弃权和支持方向的差异。
        OneHotEncoder(categories=[[-1, 0, 1] for _ in VOTE_COLUMNS]),
        LogisticRegression(max_iter=1000, random_state=config["random_seed"]),
    )
    classifier.fit(training[VOTE_COLUMNS], training["label"].astype(int))
    bundle = {
        "classifier": classifier, "dataset": dataset, "function_versions": versions,
        "skipped_count": removed, "data_origin": str(manual_path) if manual_path is not None else "COLD",
    }
    test = dataset["split"].eq("test")
    dataset["prediction"] = pd.Series(pd.NA, index=dataset.index, dtype="Int8")
    dataset.loc[test, "prediction"] = predict_votes(bundle, dataset[test])
    bundle["metrics"] = evaluate_vote_classifier(bundle)

    directory = output_directory(config)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        temporary = Path(temp)
        dataset.to_csv(temporary / "posts.csv", index=False, encoding="utf-8-sig")
        save_metrics(bundle["metrics"], temporary / "metrics.json")
        bundle["posts_csv"] = publish_posts_csv(temporary / "posts.csv", directory)
        joblib.dump(bundle, temporary / "model.joblib", compress=3)
        for name in ("metrics.json", "model.joblib"):
            (temporary / name).replace(directory / name)
    return bundle


def load_vote_classifier(config: dict) -> dict:
    path = output_directory(config) / "model.joblib"
    if not path.is_file():
        raise FileNotFoundError("请先在「最终分类器」训练模型，或运行 python scripts/train.py。")
    return joblib.load(path)
