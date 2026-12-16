"""未来替换分类器时应遵循的最小接口。"""

from __future__ import annotations

from typing import Protocol


class BinaryClassifier(Protocol):
    """二分类器需要能训练、预测类别并输出风险类别概率。"""

    def fit(self, features, labels): ...

    def predict(self, features): ...

    def predict_proba(self, features): ...
