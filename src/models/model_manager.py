"""模型文件的保存与加载；向量器、分类器和元信息必须成套保存。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


MODEL_VERSION = "0.1.0"


def save_model_bundle(
    model_path: str | Path,
    *,
    vectorizer: object,
    classifier: object,
    metadata: dict[str, Any],
    metadata_path: str | Path | None = None,
) -> None:
    """保存可直接预测的模型包，并额外输出方便人工查看的 JSON 元信息。"""
    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_version": MODEL_VERSION,
        "vectorizer": vectorizer,
        "classifier": classifier,
        "metadata": metadata,
    }
    joblib.dump(bundle, output_path)

    if metadata_path is not None:
        json_path = Path(metadata_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def load_model_bundle(model_path: str | Path) -> dict[str, Any]:
    """加载模型包，并检查它是否含有预测所需的核心组件。"""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型文件：{path}。请先运行训练脚本。")
    bundle = joblib.load(path)
    required_keys = {"vectorizer", "classifier", "metadata"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError(f"模型文件格式不正确：{path}")
    return bundle
