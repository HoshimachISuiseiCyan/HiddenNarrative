"""CSV 数据读取、字段校验与标准化入口。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import warnings

import pandas as pd

from .data_processor import preprocess_posts


InvalidRowPolicy = Literal["drop", "raise"]
REQUIRED_COLUMNS = ("id", "text")
ALLOWED_LABELS = {0, 1}


class DataValidationError(ValueError):
    """输入数据不满足项目统一格式时抛出的清晰错误。"""


def _normalize_label(value: object) -> int | None:
    """将合法的 0/1 标签标准化为整数；其他值返回 None。"""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, bool):
        return int(value)
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    if numeric_value in ALLOWED_LABELS:
        return int(numeric_value)
    return None


def load_posts_csv(
    csv_path: str | Path,
    *,
    require_label: bool = False,
    invalid_row_policy: InvalidRowPolicy = "drop",
    preserve_text: bool = False,
) -> pd.DataFrame:
    """读取帖子 CSV，并返回统一字段的数据表。

    ``id`` 和 ``text`` 为必要字段，``context`` 可省略并自动补为空字符串。
    未标注原始数据可以不含 ``label``；人工标注数据应传入
    ``require_label=True``。单行空文本、空/重复 ID 或非法标签可按默认策略
    丢弃并给出警告，避免一条坏数据中断整个批次。
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 CSV 文件：{path}")
    if invalid_row_policy not in {"drop", "raise"}:
        raise ValueError("invalid_row_policy 只能是 'drop' 或 'raise'。")

    try:
        posts = pd.read_csv(path, dtype={"id": "string", "text": "string", "context": "string"})
    except UnicodeDecodeError as error:
        raise DataValidationError(f"无法按 UTF-8 读取 CSV：{path}。请将文件保存为 UTF-8 编码。") from error
    except pd.errors.EmptyDataError as error:
        raise DataValidationError(f"CSV 文件为空：{path}") from error
    except pd.errors.ParserError as error:
        raise DataValidationError(f"CSV 格式无法解析：{path}。请检查分隔符和引号。") from error

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in posts.columns]
    if missing_columns:
        raise DataValidationError(
            f"CSV 缺少必要字段：{', '.join(missing_columns)}。至少需要字段：id、text。"
        )
    if require_label and "label" not in posts.columns:
        raise DataValidationError("人工标注数据缺少必要字段 'label'，标签只能是 0 或 1。")

    original_text = posts["text"]
    posts = preprocess_posts(posts)
    posts["id"] = posts["id"].fillna("").astype(str).str.strip()

    has_label_column = "label" in posts.columns
    if has_label_column:
        posts["label"] = posts["label"].map(_normalize_label).astype("Int64")
    else:
        posts["label"] = pd.Series(pd.NA, index=posts.index, dtype="Int64")

    invalid_mask = posts["id"].eq("") | posts["text"].eq("") | posts["id"].duplicated(keep=False)
    # 弱标签 CSV 会保留一个全为空的 label 列；该列不应被误认为人工标注。
    has_actual_label = has_label_column and posts["label"].notna().any()
    if require_label or has_actual_label:
        invalid_mask |= posts["label"].isna()

    invalid_count = int(invalid_mask.sum())
    if invalid_count:
        message = f"发现 {invalid_count} 条无效记录（空/重复 id、空 text 或非法 label）。"
        if invalid_row_policy == "raise":
            raise DataValidationError(message + "请修正数据后重试。")
        warnings.warn(message + " 已自动跳过这些记录。", UserWarning, stacklevel=2)
        posts = posts.loc[~invalid_mask].copy()

    if preserve_text:
        posts["text"] = original_text.loc[posts.index]

    # 将核心字段排在前面，新增的未来字段保持不丢失。
    core_columns = ["id", "text", "context", "label"]
    other_columns = [column for column in posts.columns if column not in core_columns]
    return posts[core_columns + other_columns].reset_index(drop=True)
