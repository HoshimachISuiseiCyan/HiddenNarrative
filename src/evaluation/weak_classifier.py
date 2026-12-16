"""用留出的人工标签评估无人工标注训练的分类器。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from src.data.data_processor import normalize_text
from src.evaluation.metrics import evaluate_predictions
from src.labeling.explicit_training import text_key
from src.models.vote_classifier import load_vote_classifier
from src.models.weak_text_classifier import checkpoint_path, load_weak_classifier


def model_signature(bundle: dict) -> str:
    """用模型与实际训练正文识别对应评估结果。"""
    rows = bundle["dataset"]
    used = rows["split"].eq("train") & rows["weak_label"].isin([0, 1])
    return joblib.hash((bundle["model"], rows.loc[used, "text"].tolist()))


def result_path(config: dict) -> Path:
    return checkpoint_path(config).with_name("manual_test.joblib")


def evaluate_weak_classifier(config: dict) -> dict:
    """只取共享快照的人工测试集，排除与弱标签训练集重复的正文。"""
    bundle = load_weak_classifier(config)
    shared = load_vote_classifier(config)
    dataset = shared["dataset"]
    test = dataset.loc[dataset["split"].eq("test"), ["id", "text", "source", "label"]].copy()
    used = bundle["dataset"]
    used = used[used["split"].eq("train") & used["weak_label"].isin([0, 1])]
    original_count = len(test)
    known = set(used["text"].map(text_key))
    test = test[~test["text"].map(text_key).isin(known)].reset_index(drop=True)
    if test.empty:
        raise ValueError("共享快照没有可用的人工测试帖。请准备与弱标签训练集分开的人工测试数据。")

    test["prediction"] = bundle["model"].predict(test["text"].map(normalize_text))
    test["result"] = "正确"
    test.loc[test["label"].eq(0) & test["prediction"].eq(1), "result"] = "误报"
    test.loc[test["label"].eq(1) & test["prediction"].eq(0), "result"] = "漏报"
    result = {
        "model_signature": model_signature(bundle), "origin": shared["data_origin"],
        "excluded_count": original_count - len(test),
        "metrics": evaluate_predictions(test["label"], test["prediction"]),
        "predictions": test,
    }
    path = result_path(config)
    with TemporaryDirectory(dir=path.parent) as temporary:
        temp_path = Path(temporary) / path.name
        joblib.dump(result, temp_path, compress=3)
        temp_path.replace(path)
    return result


def load_weak_test_result(config: dict, bundle: dict) -> dict | None:
    """只展示当前模型对应的人工测试结果。"""
    path = result_path(config)
    if not path.is_file():
        return None
    result = joblib.load(path)
    return result if result["model_signature"] == model_signature(bundle) else None
