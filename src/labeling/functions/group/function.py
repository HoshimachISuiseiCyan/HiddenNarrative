"""针对群体的贬低函数及其训练数据映射。"""

from pathlib import Path

from src.labeling.labeling_functions import RISK

from ..common import FunctionSpec, cold_fine_grained


def prepare_data(seed: int):
    """将 COLD 细分类别 2 作为当前函数的正例。"""
    return cold_fine_grained(2, seed)


SPEC = FunctionSpec(
    "lf_group_derogation", "针对群体的贬低", "从 COLD 的群体攻击标注学习针对群体的攻击和贬低。",
    Path(__file__).parent, RISK, prepare_data,
)
