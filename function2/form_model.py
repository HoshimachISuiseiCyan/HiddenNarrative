"""学习改写位置。只看当前字符、邻字、拼音和原始 emoji 码位，不查攻击词典。"""
from functools import lru_cache
import json
import unicodedata

import numpy as np
import regex
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from encoder import readings


HASHER = FeatureHasher(n_features=2**18, input_type="string", alternate_sign=False, dtype=np.float32)
EMOJI = regex.compile(r"\p{Extended_Pictographic}|\p{Regional_Indicator}|\p{Emoji_Modifier}|\u20e3")


@lru_cache(maxsize=8192)
def emoji(ch):
    return bool(EMOJI.fullmatch(ch))


def positions(text, indices):
    """字形不同但音近的写法可共享拼音特征；表情保留具体字符和左右搭配。"""
    pronunciations = [p.rstrip("12345") for p in readings(text)]
    cs = ["<首>"] + list(text) + ["<尾>"]
    ps = ["<首>"] + pronunciations + ["<尾>"]
    for i in indices:
        left, ch, right = cs[i:i+3]
        before, sound, after = ps[i:i+3]
        observation = ["字"+ch, "类"+unicodedata.category(ch), "音"+sound,
                       "左字"+left, "右字"+right, "左搭"+left+ch, "右搭"+ch+right,
                       "两侧"+left+"|"+right, "左音搭"+before+"|"+sound,
                       "右音搭"+sound+"|"+after, "左字现音"+left+"|"+sound,
                       "现音右字"+sound+"|"+right, "左音现字"+before+"|"+ch,
                       "现字右音"+ch+"|"+after]
        if emoji(ch):
            observation.extend(["是表情", f"表情码{ord(ch):X}", "表情左"+left, "表情右"+right])
        yield observation


def fit_form(frame):
    """正例来自原帖/改写的字符对齐。每帖保留改写、邻字、表情和抽样的普通字。"""
    rng = np.random.default_rng(42)
    targets = []

    def rows():
        for row in frame.itertuples():
            mark = np.zeros(len(row.text), dtype=bool)
            for a, b in json.loads(row.spans):
                mark[a:b] = True
            keep = set(np.flatnonzero(mark))
            for i, ch in enumerate(row.text):
                if emoji(ch) or (i > 0 and mark[i-1]) or (i+1 < len(mark) and mark[i+1]):
                    keep.add(i)
            ordinary = [i for i in range(len(mark)) if i not in keep]
            if len(ordinary) > 12:
                ordinary = rng.choice(ordinary, 12, replace=False)
            keep.update(ordinary)
            indices = sorted(keep)
            targets.extend(mark[indices])
            yield from positions(row.text, indices)

    features = HASHER.transform(rows())
    if len(set(targets)) != 2:
        raise ValueError("训练集需要同时有改写位置和正常字符。")
    head = LogisticRegression(C=1.0, solver="liblinear", random_state=42, max_iter=200)
    return head.fit(features, targets)


def form_scores(head, texts):
    """按批计算每个原文字符的分数，以便整帖判断和页面高亮使用同一份结果。"""
    scores = []
    for start in range(0, len(texts), 64):
        group = texts[start:start+64]
        matrix = HASHER.transform(item for text in group for item in positions(text, range(len(text))))
        probabilities = head.predict_proba(matrix)[:, 1]
        cuts = np.cumsum([len(t) for t in group])[:-1]
        scores.extend(np.split(probabilities, cuts))
    return scores


def spans_over(scores, threshold):
    """将相邻命中字符合并为原文左闭右开区间。"""
    edges = np.flatnonzero(np.diff(np.r_[False, scores >= threshold, False]))
    return edges.reshape(-1, 2).tolist()
