"""面向隐性叙事识别的轻量文本预处理。"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd


def normalize_text(value: Any) -> str:
    """将单个文本转为稳定格式，但保留 Emoji、拼音缩写和特殊符号。

    本函数刻意不进行分词、去停用词或删除标点等过度清洗，避免丢失
    谐音、网络黑话及其他可能具有风险识别价值的表达。
    """
    if value is None or pd.isna(value):
        return ""

    text = str(value).replace("\u3000", " ")
    # 合并连续空白；换行和制表符在此阶段视为普通空白。
    return re.sub(r"\s+", " ", text).strip()


def preprocess_posts(posts: pd.DataFrame) -> pd.DataFrame:
    """标准化 ``text`` 与 ``context`` 字段，返回副本而不修改输入数据。

    Parameters
    ----------
    posts:
        至少含有 ``text`` 列的数据表。``context`` 缺失时会自动补为空字符串。
    """
    if "text" not in posts.columns:
        raise ValueError("预处理失败：数据中缺少必要字段 'text'。")

    result = posts.copy()
    if "context" not in result.columns:
        result["context"] = ""

    result["text"] = result["text"].map(normalize_text)
    result["context"] = result["context"].map(normalize_text)
    return result
