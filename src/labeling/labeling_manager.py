"""标注函数注册与批量调用，不承担标签融合职责。"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from .labeling_functions import (
    ABSTAIN,
    DICTIONARY_KEYS,
    LabelingFunction,
    build_dictionary_function,
)


class LabelingManager:
    """管理名称唯一的标注函数，并将投票结果写入独立列。"""

    def __init__(self) -> None:
        self._functions: dict[str, LabelingFunction] = {}

    @property
    def function_names(self) -> list[str]:
        """返回注册顺序下的函数名称，供融合模块选择投票列。"""
        return list(self._functions)

    def register(self, name: str, function: LabelingFunction) -> None:
        """注册一个统一接口的标注函数，禁止同名规则被意外覆盖。"""
        if not name.startswith("lf_"):
            raise ValueError("标注函数名称应以 'lf_' 开头，例如 'lf_explicit'。")
        if name in self._functions:
            raise ValueError(f"标注函数已存在：{name}")
        self._functions[name] = function

    def apply(self, posts: pd.DataFrame) -> pd.DataFrame:
        """对每条帖子运行全部标注函数，返回含投票列的副本。"""
        if "text" not in posts.columns:
            raise ValueError("无法执行标注：缺少 'text' 列。")
        result = posts.copy()
        if "context" not in result.columns:
            result["context"] = ""

        for name, function in self._functions.items():
            # 单条规则异常时选择弃权，避免一条异常文本中断整批弱标注。
            def apply_one(row: pd.Series) -> int:
                try:
                    vote = function(str(row["text"]), str(row["context"]))
                except (TypeError, ValueError):
                    return ABSTAIN
                return vote if vote in {-1, 0, 1} else ABSTAIN

            result[name] = result.apply(apply_one, axis=1).astype("int8")
        return result


def build_default_manager(
    dictionaries: Mapping[str, list[str]], *, explicit_lf: LabelingFunction | None = None
) -> LabelingManager:
    """创建五个标注函数，允许为风险词函数提供已训练模型。"""
    required_keys = {"risk_terms", "euphemism_terms", "pinyin_terms", "risk_context", "safe_context"}
    missing_keys = required_keys - dictionaries.keys()
    if missing_keys:
        raise ValueError(f"词典缺少必要项：{', '.join(sorted(missing_keys))}")

    manager = LabelingManager()
    for name in DICTIONARY_KEYS:
        function = explicit_lf if name == "lf_explicit" and explicit_lf is not None else build_dictionary_function(name, dictionaries)
        manager.register(name, function)
    return manager
