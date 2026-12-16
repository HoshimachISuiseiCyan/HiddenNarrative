"""逐字读音对齐。允许多音字、变调和有限的声韵差异，不收录攻击词。"""
from functools import lru_cache
import re
from pypinyin import Style, pinyin
from spans.model import HAN, LIMIT

INITIAL = re.compile(r"zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw]")
NEAR_INITIAL = ({"z","zh"}, {"c","ch"}, {"s","sh"}, {"l","n"}, {"f","h"},
                {"r","l"}, {"b","p"}, {"d","t"}, {"g","k"}, {"j","q"})
NEAR_FINAL = ({"an","ang"}, {"en","eng"}, {"in","ing"}, {"ian","iang"},
              {"uan","uang"}, {"un","ong"}, {"ei","ui"}, {"ie","i"})


@lru_cache(maxsize=8192)
def readings(char):
    return tuple(s for s in pinyin(char, style=Style.TONE3, heteronym=True,
                                   neutral_tone_with_five=True, errors="default")[0]
                 if re.fullmatch("[a-zv]+[1-5]",s))


def split(sound):
    onset = INITIAL.match(sound)
    pos = onset.end() if onset else 0
    return sound[:pos], sound[pos:-1]


def distance(x,y):
    if x == y:
        return 0
    if x[:-1] == y[:-1]:
        return 1
    a,b = split(x)
    c,d = split(y)
    if (a == c and {b,d} in NEAR_FINAL) or (b == d and {a,c} in NEAR_INITIAL):
        return 2
    return 3


def compare(raw, restored):
    """返回最接近的一组可能读音。只有发生变化的位置需要过音近检查。"""
    if raw == restored:
        return False, "原写未变", ""
    if not 0 < len(raw) == len(restored) <= LIMIT or not HAN.fullmatch(raw) or not HAN.fullmatch(restored):
        return False, "需等长汉字", ""
    pairs = []
    worst = 0
    for x,y in zip(raw,restored,strict=True):
        if x == y:
            continue
        options = [(distance(a,b),a,b) for a in readings(x) for b in readings(y)]
        if not options:
            return False,"读音未知",""
        level,a,b = min(options,key=lambda t:t[0])
        worst = max(worst,level)
        pairs.append(f"{x} {a} → {y} {b}")
    return worst < 3, ("同音同调","同音异调","近音","读音不符")[worst], " · ".join(pairs)
