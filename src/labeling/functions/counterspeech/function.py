"""反对攻击的立场函数及其训练数据映射。"""

from pathlib import Path

from src.labeling.labeling_functions import SAFE

from ..common import FunctionSpec, cold_fine_grained


def prepare_data(seed: int):
    """将 COLD 细分类别 3 作为当前函数的正例。"""
    return cold_fine_grained(3, seed)


SPEC = FunctionSpec(
    "lf_counterspeech", "反对攻击的立场", "从 COLD 的反偏见样本学习反对攻击的表达。",
    Path(__file__).parent, SAFE, prepare_data,
)
