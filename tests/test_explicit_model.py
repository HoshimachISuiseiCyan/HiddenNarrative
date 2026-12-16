"""风险词独立函数的回归测试。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import pandas as pd

from src.labeling.explicit_model import ExplicitRiskLF, fit_explicit_model
from src.labeling.explicit_training import score_posts, text_key, train_with_pseudo_labels


class ExplicitModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.texts = ["反复辱骂对方", "公然辱骂别人", "进行恶意攻击", "有人恶意攻击",
                     "欢迎社区交流", "欢迎学习交流", "分享图书心得", "分享读书心得"]
        cls.model = fit_explicit_model(cls.texts, [1, 1, 1, 1, 0, 0, 0, 0], seed=42)

    def test_unseen_expression_can_use_shorter_fragments(self) -> None:
        # 完整表达刻意未出现在训练数据中，检验对已见短片段的组合能力。
        text = "辱骂攻击"
        self.assertFalse(any(text in example for example in self.texts))
        result = ExplicitRiskLF(self.model, 0.5).explain(text)
        self.assertEqual(result["vote"], 1)
        self.assertTrue(result["spans"])
        for span in result["spans"]:
            self.assertEqual(span["text"], text[span["start"]:span["end"]])

    def test_vote_is_consistent_with_batch_scores_and_saved_model(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lf.joblib"
            joblib.dump(dict(lf_name="lf_explicit", version=2, model=self.model, threshold=0.5), path)
            lf = ExplicitRiskLF.load(path)
            texts = ["辱骂攻击", "交流心得", "🫠"]
            votes = [lf(text, context="这段上下文不参与评分") for text in texts]
            expected = [1 if score >= 0.5 else -1 for score in score_posts(self.model, texts)]
            self.assertEqual(votes, expected)
            self.assertEqual(votes, [1, -1, -1])
            self.assertEqual(lf(" "), -1)

    def test_pseudo_labels_exclude_demo_test_and_project_manual(self) -> None:
        train = pd.DataFrame({"key": [text_key("训练样本")]})
        dev = pd.DataFrame({"key": [text_key("验证样本")]})
        test = pd.DataFrame({"key": [text_key("测试样本")]})
        manual = pd.DataFrame({"id": ["m1"], "text": ["人工样本"]})
        raw = pd.DataFrame({"id": ["d1", "t1", "m1", "m2"],
                            "text": ["示例", "测试 样本！", "不同正文", "人工样本"],
                            "source": ["demo_only", "real", "real", "real"]})
        result, info = train_with_pseudo_labels(self.model, train, dev, test, raw, manual, seed=42)
        self.assertIs(result, self.model)
        self.assertEqual(info["candidates"], 0)
        self.assertFalse(info["accepted"])
