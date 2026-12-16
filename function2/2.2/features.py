"""选配的谐音候选提议器。只从训练帖的片段位置学习，向固定底座提供可忽略的提示。"""
from hashlib import sha256
from pathlib import Path
from itertools import islice

from pypinyin import lazy_pinyin
from spans.model import candidates
from download_model import MODEL_SHA, BUILD

ROOT = Path(__file__).resolve().parent
_hash = sha256((MODEL_SHA+BUILD).encode())
for name in ("features.py","phonetics.py","local_llm.py","spans/model.py","inference.py","detector.py","context_check.py","learning.py","training_plan.py"):
    _hash.update((ROOT/name).read_bytes())
FORMAT = _hash.hexdigest()


def attributes(text):
    sounds = lazy_pinyin(text,errors=lambda s:list(s))
    for a,b in candidates(text):
        raw = text[a:b]
        left, right = text[max(0,a-3):a], text[b:b+3]
        yield (a,b), {
            "字/"+raw:1., "音/"+"/".join(sounds[a:b]):1.5,
            "首/"+raw[0]:.4, "末/"+raw[-1]:.4, "长/"+str(b-a):.25,
            "前/"+left:.4, "后/"+right:.4, "邻/"+left[-1:]+"_"+right[:1]:.6,
            "前音/"+"/".join(sounds[max(a-2,0):a]):.4,
            "后音/"+"/".join(sounds[b:b+2]):.4,
        }


def ranked(text, head):
    pairs = list(attributes(text))
    if not pairs:
        return []
    positions, features = zip(*pairs)
    matrix = head["mapper"].transform(features)
    scores = head["clf"].predict_proba(matrix)[:,1]
    return sorted(zip(map(float,scores),positions), reverse=True)


def hints_for(text, model):
    if not model.get("head"):
        return []
    if model["head"].get("policy")=="context-v2":
        from learning import score_text
        return [text[a:b] for a,b,_,s in score_text(text,model["head"]) if s>=model["cut"]]
    ranked_spans = ranked(text,model["head"])
    return list(dict.fromkeys(text[a:b] for score,(a,b) in ranked_spans[:3] if score>=model["cut"]))


def fit(entries, dev, progress=None):
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import precision_recall_curve
    import numpy as np
    mapper = FeatureHasher(n_features=2**18, input_type="dict")
    clf = SGDClassifier(loss="log_loss",random_state=22,average=True)
    # 按批训练，避免在内存中一次展开长帖的所有汉字区间。
    count = 0
    generator = np.random.default_rng(22)
    for epoch in range(4):
        order = iter(generator.permutation(len(entries)))
        for offset in range(0,len(entries),64):
            rows, targets, weights = [],[],[]
            for i in islice(order,64):
                row = entries[i]
                labels = set(map(tuple,row["spans"]))
                for span, feature in attributes(row["text"]):
                    hit = span in labels
                    rows.append(feature)
                    targets.append(int(hit))
                    weights.append(row["weight"] * (6. if hit else 1.))
            if rows:
                clf.partial_fit(mapper.transform(rows),targets,classes=[0,1],sample_weight=weights)
            if epoch == 0:
                count += len(rows)
            if progress:
                progress(10+int(65*(epoch+offset/len(entries))/4),f"学习候选位置 · 第 {epoch+1}/4 轮")
    head = dict(mapper=mapper,clf=clf)
    if progress:
        progress(82,"验证每帖前三个候选，选择片段门槛")
    y, scores = [],[]
    for row in dev:
        gold = set(map(tuple,row["spans"]))
        for score,span in ranked(row["text"],head)[:3]:
            scores.append(score)
            y.append(int(span in gold))
    expected = sum(len(r["spans"]) for r in dev)
    if not any(y):
        raise ValueError("验证集的前三候选未覆盖任何参考片段，保留原模型。")
    p,r,cuts = precision_recall_curve(y,scores)
    r *= sum(y)/expected
    f1 = (2*p*r / np.maximum(p+r,1e-12))[:-1]
    best = int(np.argmax(f1))
    return head, count, float(cuts[best]), float(f1[best])
