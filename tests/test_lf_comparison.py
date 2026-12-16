"""验证硬投票和连续分数分别使用自己的决策方式。"""

import unittest

import pandas as pd

from src.evaluation.lf_comparison import compare_labeling_methods
from src.labeling.labeling_functions import make_context_lf, make_safe_lf
from src.labeling.risk_scoring import fit_dictionary_score, make_risk_scorer


class LabelingMethodTests(unittest.TestCase):
    def setUp(self):
        self.posts = pd.DataFrame([
            {"id": f"t{i}", "text": f"{text}{i}", "context": context, "label": label}
            for i, (text, context, label) in enumerate([("正常提醒", "公开讨论", 0)] * 12 + [("特殊渠道", "私聊", 1)] * 12)
        ])

    def test_partial_match_can_score_when_hard_vote_abstains(self):
        function = make_context_lf(["特殊渠道"], ["私聊"])
        score = make_risk_scorer(function, fit_dictionary_score(function, self.posts))
        self.assertEqual(function.hard_vote("特殊渠道", "公开讨论"), -1)
        self.assertGreater(score("特殊渠道", "公开讨论"), score("普通内容", "公开讨论"))
        self.assertLess(score("特殊渠道", "公开讨论"), score("特殊渠道", "私聊"))

    def test_safe_trigger_and_binary_methods_share_heldout_rows(self):
        safe = make_safe_lf(["正常提醒"])
        report, predictions, fits = compare_labeling_methods(
            self.posts, {"lf_safe": safe}, test_size=0.25, seed=42, threshold=0.5, min_votes=1,
        )
        self.assertEqual(safe.hard_vote("正常提醒"), 1)
        self.assertEqual(report["functions"]["lf_safe"]["target"], 0)
        self.assertEqual(predictions["id"].tolist(), report["test_ids"])
        nonrisk = predictions["label"].eq(0)
        self.assertTrue(predictions.loc[nonrisk, "hard_combined"].eq(0).all())
        self.assertTrue(predictions.loc[nonrisk, "score_combined"].eq(0).all())
        self.assertIsNone(make_risk_scorer(make_safe_lf(["改动词典"]), fits["lf_safe"]))
