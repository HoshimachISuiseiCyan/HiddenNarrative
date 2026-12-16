"""统一加载标注函数。检查单个函数时只读取它需要的模型或词典。"""

from src.utils import load_term_dictionary, resolve_project_path

from .explicit_model import ExplicitRiskLF
from .labeling_functions import DICTIONARY_KEYS, DictionaryLF, build_dictionary_function


def function_mode(config: dict, name: str) -> str:
    """获取当前配置的模式。旧配置默认使用词典。"""
    mode = config["labeling"].get("explicit", {}).get("mode", "dictionary") if name == "lf_explicit" else "dictionary"
    if mode not in {"learned", "dictionary"}:
        raise ValueError("labeling.explicit.mode 必须为 learned 或 dictionary。")
    return mode


def load_configured_function(config: dict, name: str) -> DictionaryLF | ExplicitRiskLF | None:
    """加载指定函数。模型模式缺少训练文件时返回 None，由调用方提示。"""
    if function_mode(config, name) == "learned":
        checkpoint = resolve_project_path(config["labeling"]["explicit"]["checkpoint_path"])
        return ExplicitRiskLF.load(checkpoint) if checkpoint.is_file() else None

    dictionaries = {key: load_term_dictionary(config["dictionaries"][f"{key}_path"])
                    for key in DICTIONARY_KEYS[name]}
    return build_dictionary_function(name, dictionaries)
