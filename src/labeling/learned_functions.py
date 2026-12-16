"""网页和命令行共用的五个独立模型。"""

import joblib
import pandas as pd

from .functions.common import LearnedFunction
from .functions.counterspeech.function import SPEC as COUNTERSPEECH
from function1.baseline.function import SPEC as DIRECT
from .functions.group.function import SPEC as GROUP
from .functions.individual.function import SPEC as INDIVIDUAL
from function2.baseline.function import SPEC as VARIANT


FUNCTIONS = {spec.name: spec for spec in (DIRECT, VARIANT, INDIVIDUAL, GROUP, COUNTERSPEECH)}


def load_function(name: str) -> LearnedFunction:
    """只加载所选函数自己的模型。"""
    spec = FUNCTIONS[name]
    if not spec.checkpoint.is_file():
        raise FileNotFoundError(f"{spec.title}未训练，请运行 python scripts/train_labeling_functions.py --function {name}")
    bundle = joblib.load(spec.checkpoint)
    if bundle["name"] != name or bundle["positive_vote"] != spec.positive_vote:
        raise ValueError(f"模型与所选函数不匹配：{spec.checkpoint}")
    return LearnedFunction(bundle)


def load_functions() -> dict[str, LearnedFunction]:
    return {name: load_function(name) for name in FUNCTIONS}


def function_versions(functions: dict[str, LearnedFunction]) -> dict[str, str | None]:
    return {name: function.version for name, function in functions.items()}


def vote_posts(posts: pd.DataFrame, functions: dict[str, LearnedFunction] | None = None) -> pd.DataFrame:
    """把各函数的离散票写入独立列。"""
    result = posts.copy()
    texts = result["text"].tolist()
    active = load_functions() if functions is None else functions
    for name, function in active.items():
        result[name] = function.vote_many(texts)
    return result
