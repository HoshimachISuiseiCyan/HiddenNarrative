"""弱监督标注函数与注册管理器测试。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from src.labeling.labeling_functions import make_context_lf, make_pinyin_lf, make_safe_lf
from src.labeling.configured_functions import load_configured_function
from src.labeling.labeling_manager import build_default_manager


class LabelingFunctionTests(unittest.TestCase):
    def test_context_explanation_shows_missing_condition_and_matches_vote(self) -> None:
        function = make_context_lf(["特殊渠道"], ["私聊"])
        for context, expected in [("私聊了解", ["私聊"]), ("公开交流", [])]:
            detail = function.explain("有特殊渠道", context)
            self.assertEqual(detail["vote"], function("有特殊渠道", context))
            self.assertEqual(detail["matches"], {"正文": ["特殊渠道"], "上下文": expected})

    def test_safe_explanation_locates_hit_by_field(self) -> None:
        function = make_safe_lf(["反诈宣传", "安全 提醒"])
        self.assertEqual(function.explain("请阅读", "反诈宣传"),
                         {"vote": 0, "matches": {"正文": [], "上下文": ["反诈宣传"]}})
        self.assertEqual(function.explain("安全", "提醒")["matches"]["正文和上下文拼接处"], ["安全 提醒"])

    def test_loading_one_function_does_not_require_unrelated_dictionaries(self) -> None:
        config = {"labeling": {}, "dictionaries": {"pinyin_terms_path": "selected.txt"}}
        with patch("src.labeling.configured_functions.load_term_dictionary", return_value=["fz"]) as read:
            function = load_configured_function(config, "lf_pinyin")
        read.assert_called_once_with("selected.txt")
        self.assertEqual(function.explain("了解 FZ")["vote"], 1)
        self.assertEqual(function.explain("frozen")["vote"], -1)

    def test_pinyin_is_case_insensitive_and_matches_whole_word(self) -> None:
        function = make_pinyin_lf(["fz"])
        self.assertEqual(function("有 FZ 吗"), 1)
        self.assertEqual(function("frozen"), -1)

    def test_context_requires_both_expression_and_context(self) -> None:
        function = make_context_lf(["特殊渠道"], ["私聊"])
        self.assertEqual(function("有特殊渠道", "请私聊我"), 1)
        self.assertEqual(function("有特殊渠道", "公开讨论"), -1)

    def test_safe_rule_votes_safe(self) -> None:
        self.assertEqual(make_safe_lf(["反诈宣传"])("这是反诈宣传内容"), 0)

    def test_manager_adds_one_column_per_function(self) -> None:
        manager = build_default_manager(
            {
                "risk_terms": ["诈骗"],
                "euphemism_terms": ["特殊渠道"],
                "pinyin_terms": ["fz"],
                "risk_context": ["私聊"],
                "safe_context": ["反诈宣传"],
            }
        )
        result = manager.apply(pd.DataFrame({"id": ["p1"], "text": ["诈骗"], "context": [""]}))
        self.assertEqual(result.loc[0, "lf_explicit"], 1)
        self.assertEqual(set(manager.function_names), {"lf_explicit", "lf_euphemism", "lf_pinyin", "lf_context", "lf_safe"})


if __name__ == "__main__":
    unittest.main()
