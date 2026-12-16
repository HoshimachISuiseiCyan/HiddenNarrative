"""针对个人的攻击函数及其训练数据映射。"""

from pathlib import Path

from src.labeling.labeling_functions import RISK

from ..common import FunctionSpec, cold_fine_grained


def prepare_data(seed: int):
    """将 COLD 细分类别 1 作为当前函数的正例。"""
    return cold_fine_grained(1, seed)


SPEC = FunctionSpec(
    "lf_individual_attack", "针对个人的攻击", "从 COLD 的个人攻击标注学习针对具体个人的攻击。",
    Path(__file__).parent, RISK, prepare_data,
)
