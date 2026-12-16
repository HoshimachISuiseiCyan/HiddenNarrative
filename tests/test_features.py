"""字符级 TF-IDF 特征提取测试。"""

from __future__ import annotations

import unittest

from src.features import CharTfidfVectorizer


class FeatureTests(unittest.TestCase):
    def test_fit_and_transform_with_context(self) -> None:
        vectorizer = CharTfidfVectorizer(ngram_range=(1, 2), max_features=100)
        train_features = vectorizer.fit_transform(["正常聊天", "风险表达"], ["社区讨论", "请私聊"])
        new_features = vectorizer.transform(["风险表达"], ["请私聊"])
        self.assertEqual(train_features.shape[0], 2)
        self.assertEqual(new_features.shape[0], 1)
        self.assertGreater(train_features.shape[1], 0)

    def test_combine_text_keeps_context_boundary(self) -> None:
        self.assertEqual(CharTfidfVectorizer.combine_text("正文", "上下文"), "正文 [上下文] 上下文")


if __name__ == "__main__":
    unittest.main()
