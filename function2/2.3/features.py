"""冻结大模型，只学习表情、左右语境和语义判断的组合。"""
from contextlib import closing
from hashlib import sha256
import json
import os
import sqlite3

import emoji
import regex

from download_model import BUILD, CACHE, MODEL_SHA, ROOT
from inference import read_symbol
from spans.model import candidates, name_of, HIGH, LOW

_hash = sha256((MODEL_SHA + BUILD + emoji.__version__ + regex.__version__).encode())
for name in ("features.py", "local_llm.py", "spans/model.py", "inference.py", "detector.py", "training_plan.py"):
    _hash.update((ROOT / name).read_bytes())
FORMAT = _hash.hexdigest()


def evidence(text, a, b):
    # 只有训练进程进行磁盘缓存。单帖检查不向磁盘保存正文或预测。
    if os.getenv("FN23_TRAIN_CACHE") != "1":
        return read_symbol(text, a, b)
    key = sha256(f"{FORMAT}:{a}:{b}:{text}".encode()).hexdigest()
    CACHE.mkdir(exist_ok=True)
    with closing(sqlite3.connect(CACHE / "features.sqlite3", timeout=10)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        cached = db.execute("SELECT payload FROM features WHERE key=?", (key,)).fetchone()
        if cached:
            return json.loads(cached[0])
        value = read_symbol(text, a, b)
        with db:
            db.execute("INSERT OR REPLACE INTO features VALUES (?,?)", (key, json.dumps(value)))
        return value


def attributes(text, pos, item):
    a, b = pos
    raw = text[a:b].replace("\ufe0f", "")
    left, right = text[max(a-8, 0):a], text[b:b+8]
    row = {"表情/" + raw: 1., "图标/" + name_of(text[a:b]): .5,
           "用法/" + item["role"]: 1., "还原/" + item["word"]: .65,
           "语义": 2 * item["score"] - 1, "前后/" + left[-1:] + "|" + right[:1]: .7}
    for size in (1, 2, 3):
        for side, part in (("左", left[-size:]), ("右", right[:size])):
            if part:
                row[side + str(size) + "/" + part] = .7
                row[side + raw + "/" + part] = .6
        for part in (left, right):
            for i in range(len(part) - size + 1):
                row["语境/" + part[i:i+size]] = .25
    return row


def decision(item, score, cut=None):
    if cut is None:
        if item["role"] == "A" and score >= HIGH:
            return "命中"
        if item["role"] not in ("A", "E") and score <= LOW:
            return "未检出"
    else:
        if score >= cut:
            return "命中"
        if score <= min(.35, cut - .1):
            return "未检出"
    return "待复核"


def encode(rows, progress=None):
    features, labels, weak, llm_scores, posts = [], [], [], [], []
    for i, row in enumerate(rows):
        gold = set(map(tuple, row["spans"]))
        for pos in candidates(row["text"]):
            item = evidence(row["text"], *pos)
            features.append(attributes(row["text"], pos, item))
            labels.append(int(pos in gold))
            weak.append(row.get("weight", 1.) < 1.)
            llm_scores.append(item["score"])
            posts.append(i)
        if progress and (i % 5 == 0 or i + 1 == len(rows)):
            progress(i + 1, len(rows))
    return features, labels, weak, llm_scores, posts


def fit(entries, dev, progress=None):
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    def stage(start, span, name):
        if progress:
            return lambda n, total: progress(start + int(span*n/total), f"{name} · {n}/{total} 条")

    raw, y, weak, _, _ = encode(entries, stage(8, 48, "提取训练表情和语境"))
    held, gold, _, llm_scores, posts = encode(dev, stage(56, 16, "提取验证表情和语境"))
    mapper = DictVectorizer()
    train_x = mapper.fit_transform(raw)
    dev_x = mapper.transform(held)
    y, weak, gold = np.array(y), np.array(weak), np.array(gold, dtype=bool)
    llm_scores, posts = np.array(llm_scores), np.array(posts)
    expected = np.array([bool(r["spans"]) for r in dev])
    if len(set(y)) != 2 or len(set(gold)) != 2:
        raise ValueError("训练集和验证集各需含攻击和非攻击两种表情片段。")

    def metrics(positive):
        pred = np.zeros(len(dev), dtype=bool)
        pred[posts[positive]] = True
        hits = int(np.sum(pred & expected))
        return dict(post_f1=2 * hits / max(1, int(pred.sum()+expected.sum())),
                    span_f1=2 * int((gold & positive).sum()) / max(1, int(gold.sum()+positive.sum())),
                    precision=hits / max(1, int(pred.sum())), recall=hits / max(1, int(expected.sum())))

    def rank(row):
        return (row["span_f1"], row["post_f1"], row["precision"], -abs(row["cut"]-.55))

    comparison = []
    best, winner = None, None
    for weight in ([.05, .2, .5] if weak.any() else [.05]):
        if progress:
            progress(74, f"拟合片段分类器并验证 · 弱标签权重 {weight:g}")
        clf = LogisticRegression(max_iter=400, random_state=23, solver="liblinear")
        clf.fit(train_x, y, sample_weight=np.where(weak, weight, 1.))
        learned = clf.predict_proba(dev_x)[:, 1]
        scores = []
        for alpha in (.5, .25, .75, 0.):
            combined = (1.-alpha)*learned + alpha*llm_scores
            for cut in (.35, .4, .45, .5, .55, .6, .65, .7, .75, .8):
                scores.append(dict(weight=weight, alpha=alpha, cut=cut, **metrics(combined >= cut)))
        pick = max(scores, key=rank)
        comparison.append(pick)
        if best is None or rank(pick) > rank(best):
            best, winner = pick, clf
    head = dict(policy="emoji-v1", mapper=mapper, clf=winner, selected=best, comparison=comparison,
                weak_weight=best["weight"])
    return head, len(y), best["cut"], best["span_f1"]
