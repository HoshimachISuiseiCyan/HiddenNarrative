"""可替换的字符级 TF-IDF 特征提取器。"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class CharTfidfVectorizer:
    """封装第一版中文字符级 TF-IDF，统一训练与预测时的文本拼接方式。"""

    def __init__(
        self,
        *,
        ngram_range: tuple[int, int] = (2, 5),
        max_features: int = 50000,
    ) -> None:
        # 字符级特征不依赖中文分词器，适合作为稳定、易运行的第一版方案。
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            max_features=max_features,
            dtype=np.float32,
        )

    @staticmethod
    def combine_text(text: object, context: object = "") -> str:
        """将正文和上下文拼成一个样本，并使用标记保留二者边界。"""
        text_value = "" if text is None else str(text)
        context_value = "" if context is None else str(context)
        return f"{text_value} [上下文] {context_value}" if context_value else text_value

    def fit_transform(self, texts: Iterable[object], contexts: Iterable[object] | None = None):
        """学习词表并将训练文本转为稀疏特征矩阵。"""
        documents = self._build_documents(texts, contexts)
        return self.vectorizer.fit_transform(documents)

    def transform(self, texts: Iterable[object], contexts: Iterable[object] | None = None):
        """使用已学习的词表转换新文本，不会重新拟合。"""
        return self.vectorizer.transform(self._build_documents(texts, contexts))

    def _build_documents(self, texts: Iterable[object], contexts: Iterable[object] | None) -> list[str]:
        text_list = list(texts)
        context_list = [""] * len(text_list) if contexts is None else list(contexts)
        if len(text_list) != len(context_list):
            raise ValueError("text 与 context 的数量必须一致。")
        return [self.combine_text(text, context) for text, context in zip(text_list, context_list, strict=True)]
