"""传统模型训练、保存加载与预测流程测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation import evaluate_binary_classifier
from src.models import load_model_bundle, save_model_bundle, train_traditional_model
from src.models.traditional_model import prepare_weak_training_data


class PredictionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manual_posts = pd.DataFrame(
            {
                "id": [f"m{index}" for index in range(8)],
                "text": ["日常聊天内容", "普通社区讨论", "天气真好", "分享学习资料", "诈骗转账", "非法交易", "伪造证件", "洗钱渠道"],
                "context": [""] * 8,
                "label": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        )

    def test_weak_data_overlapping_manual_data_is_removed(self) -> None:
        weak_posts = pd.DataFrame(
            {
                "id": ["m0", "w1"],
                "text": ["日常聊天内容", "额外风险表达"],
                "context": ["", ""],
                "weak_label": [0, 1],
            }
        )
        prepared = prepare_weak_training_data(weak_posts, self.manual_posts.iloc[:2], self.manual_posts)
        self.assertEqual(prepared["id"].tolist(), ["w1"])

    def test_train_save_load_and_evaluate(self) -> None:
        result = train_traditional_model(
            self.manual_posts,
            test_size=0.25,
            random_seed=7,
            ngram_range=(1, 2),
            max_features=100,
            max_iter=200,
        )
        metrics = evaluate_binary_classifier(result.vectorizer, result.classifier, result.test_posts)
        self.assertIn("f1", metrics)
        self.assertEqual(metrics["test_sample_count"], 2)

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.joblib"
            save_model_bundle(
                model_path,
                vectorizer=result.vectorizer,
                classifier=result.classifier,
                metadata=result.metadata,
            )
            bundle = load_model_bundle(model_path)
            features = bundle["vectorizer"].transform(["非法交易"], [""])
            probability = float(bundle["classifier"].predict_proba(features)[0, 1])
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
