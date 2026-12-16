"""可独立使用的弱监督标注函数。

统一返回：1 表示风险、0 表示非风险、-1 表示弃权。
每项规则通过工厂函数接收词典，方便后续新增或替换规则而不改动融合模块。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping

LabelingFunction = Callable[[str, str], int]
ABSTAIN = -1
RISK = 1
SAFE = 0


def _normalize_terms(terms: Iterable[str]) -> tuple[str, ...]:
    """清理空词并统一大小写，避免每条文本重复处理词典。"""
    return tuple(term.strip().casefold() for term in terms if term and term.strip())


def _contains_term(text: str, term: str) -> bool:
    """匹配词典项；ASCII 缩写采用完整词匹配，中文短语采用包含匹配。"""
    if term.isascii() and term.replace("_", "").isalnum():
        # 防止词典中的 fz 意外命中普通英文单词中的连续字符。
        return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None
    return term in text


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(_contains_term(text, term) for term in terms)


class DictionaryLF:
    """一组条件全部命中才投票。批量投票与单条解释共用匹配逻辑。"""

    def __init__(self, conditions: dict[str, Iterable[str]], vote: int) -> None:
        self.conditions = {field: _normalize_terms(terms) for field, terms in conditions.items()}
        self.vote = vote

    def _inputs(self, text: str, context: str) -> dict[str, str]:
        return {"正文": str(text).casefold(), "上下文": str(context).casefold(),
                "正文或上下文": f"{text} {context}".casefold()}

    def __call__(self, text: str, context: str = "") -> int:
        return self.vote if self.hard_vote(text, context) == 1 else ABSTAIN

    def hard_vote(self, text: str, context: str = "") -> int:
        """1 表示触发，-1 表示弃权。风险或非风险方向由函数定义。"""
        values = self._inputs(text, context)
        return 1 if all(_contains_any(values[field], terms) for field, terms in self.conditions.items()) else ABSTAIN

    def evidence_counts(self, text: str, context: str = "") -> list[int]:
        """分数法读取每个条件命中的不同词数，上下文部分命中也能提供信息。"""
        values = self._inputs(text, context)
        return [sum(_contains_term(values[field], term) for term in set(terms))
                for field, terms in self.conditions.items()]

    def explain(self, text: str, context: str = "") -> dict:
        """分别列出每个条件的命中词，包括导致上下文规则弃权的缺失条件。"""
        values = self._inputs(text, context)
        matches = {field: list(dict.fromkeys(term for term in terms if _contains_term(values[field], term)))
                   for field, terms in self.conditions.items()}
        vote = self.vote if all(matches.values()) else ABSTAIN
        # 正常语境按拼接后的内容判断，展示时说明词出现在正文、上下文还是拼接处。
        if "正文或上下文" in matches:
            combined = matches.pop("正文或上下文")
            matches = {field: [term for term in combined if _contains_term(values[field], term)]
                       for field in ("正文", "上下文")}
            across = [term for term in combined if term not in matches["正文"] and term not in matches["上下文"]]
            if across:
                matches["正文和上下文拼接处"] = across
        return {"vote": vote, "matches": matches}


def make_explicit_lf(terms: Iterable[str]) -> DictionaryLF:
    """构建“明确风险关键词”词典规则，仅检查帖子正文。"""
    return DictionaryLF({"正文": terms}, RISK)


def make_euphemism_lf(terms: Iterable[str]) -> DictionaryLF:
    """构建“谐音、替代表达、网络黑话”规则。"""
    return DictionaryLF({"正文": terms}, RISK)


def make_pinyin_lf(terms: Iterable[str]) -> DictionaryLF:
    """构建“拼音缩写”规则，英文缩写不区分大小写。"""
    return DictionaryLF({"正文": terms}, RISK)


def make_context_lf(risk_terms: Iterable[str], context_terms: Iterable[str]) -> DictionaryLF:
    """构建上下文规则：正文风险表达与风险上下文同时出现才投风险票。"""
    return DictionaryLF({"正文": risk_terms, "上下文": context_terms}, RISK)


def make_safe_lf(terms: Iterable[str]) -> DictionaryLF:
    """构建明确正常语境规则；正文或上下文命中即可投非风险票。"""
    return DictionaryLF({"正文或上下文": terms}, SAFE)


# 每个函数只读取自己的词典。上下文函数需要同时检查正文风险词和场景词。
DICTIONARY_KEYS = {
    "lf_explicit": ("risk_terms",),
    "lf_euphemism": ("euphemism_terms",),
    "lf_pinyin": ("pinyin_terms",),
    "lf_context": ("risk_terms", "euphemism_terms", "pinyin_terms", "risk_context"),
    "lf_safe": ("safe_context",),
}


def build_dictionary_function(name: str, dictionaries: Mapping[str, list[str]]) -> DictionaryLF:
    """按名称构建单个词典函数，供网页检查和批量标注共同使用。"""
    if name == "lf_context":
        risk, euphemism, pinyin, context = (dictionaries[key] for key in DICTIONARY_KEYS[name])
        return make_context_lf(risk + euphemism + pinyin, context)
    factories = {"lf_explicit": make_explicit_lf, "lf_euphemism": make_euphemism_lf,
                 "lf_pinyin": make_pinyin_lf, "lf_safe": make_safe_lf}
    return factories[name](dictionaries[DICTIONARY_KEYS[name][0]])
