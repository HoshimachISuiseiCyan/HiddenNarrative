"""分别学习“正文是否有攻击含义”和“哪些字像改写”，在验证集选定两项都要达到的门槛。"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
from uuid import uuid4

import joblib
import review_store as review
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from download_model import ROOT, REV
from encoder import Encoder, FEATURE_VERSION
from form_model import fit_form, form_scores, spans_over
from prepare_data import DATA, disjoint, prepare, read_split, text_key

HEAD = ROOT / "models" / "variant_attack.joblib"
RESULTS = ROOT / "results"
LATEST = RESULTS / "latest.json"


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def identities(frame):
    """按家族、实际输入及原文检查测试泄漏，保存的是当次训练使用过的指纹。"""
    texts = {text_key(s) for s in (*frame.text, *frame.original) if s.strip()}
    return {"ids": set(frame.id), "families": set(frame.family),
            "texts": {sha256(s.encode()).hexdigest() for s in texts}}


def metrics(reference, predicted):
    y, p = np.asarray(reference, dtype=bool), np.asarray(predicted, dtype=bool)
    prec, recall, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return dict(n=len(y), positive=int(y.sum()), detected=int(p.sum()), correct=int((y == p).sum()),
                tp=int((y & p).sum()), fp=int((~y & p).sum()), fn=int((y & ~p).sum()), tn=int((~y & ~p).sum()),
                precision=float(prec), recall=float(recall), f1=float(f1), accuracy=float(np.mean(y == p)),
                coverage=float(np.mean(p)))


def choose_thresholds(labels, harm, disguise):
    """只用开发集选两个阈值。优化弱目标 F1，同分优先精确率。"""
    truth = np.asarray(labels, dtype=bool)
    positives = int(truth.sum())
    best = (-1.0, -1.0)
    cuts = (0.5, 0.5)
    for a in np.arange(0.10, 0.96, 0.025):
        eligible = harm >= a
        for b in np.arange(0.10, 0.96, 0.025):
            found = eligible & (disguise >= b)
            tp = int(np.count_nonzero(found & truth))
            n = int(found.sum())
            score = (2 * tp / max(positives+n, 1), tp / max(n, 1))
            if score > best:
                best, cuts = score, (round(float(a), 3), round(float(b), 3))
    return cuts


def score_parts(encoder, bundle, texts, cache=False, progress=None):
    if bundle["features"] != FEATURE_VERSION:
        raise ValueError("当前分类头使用的底座版本不同，请重新训练。")
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("请输入非空的帖子正文。")
    vectors = (encoder.encoded_split if cache else encoder.encode)(texts, progress)
    semantic = bundle["harm_head"].predict_proba(vectors)[:,1]
    chars = form_scores(bundle["form_head"], texts)
    disguise = np.asarray([float(row.max()) if row.size else 0.0 for row in chars])
    return semantic, disguise, chars


def infer(encoder, bundle, texts, cache=False, progress=None):
    """推理接口只收正文。不接收原写对照、来源、改写类型或参考标签。"""
    harm, disguise, chars = score_parts(encoder, bundle, texts, cache, progress)
    a, b = bundle["cutoffs"]
    records = []
    for h, d, row in zip(harm, disguise, chars, strict=True):
        hit = bool(h >= a and d >= b)
        records.append(dict(hit=int(hit), vote=1 if hit else -1, harm_score=float(h),
                            form_score=float(d), spans=spans_over(row, b)))
    return records


def train(encoder, progress=None):
    train_set, dev = read_split("train"), read_split("dev")
    disjoint(train_set, dev)
    records = review.read_all()
    if records:
        disjoint(train_set, dev, read_split("test"))
        review.check_source(records, train_set.text, dev.text, text_key)
        # 复核覆盖原行，同时纠正语义头与改写位置头，不重复追加同一条。
        for index, text in train_set.text.items():
            fixed = records.get(review.identity(text))
            if fixed:
                train_set.loc[index, ["toxic", "label", "spans"]] = [
                    fixed["toxic"], fixed["label"], json.dumps(fixed["spans"])]
    if train_set.toxic.nunique() != 2 or train_set.label.nunique() != 2 or dev.label.nunique() != 2:
        raise ValueError("训练需包含攻击与非攻击样本，训练、验证都须有函数二正反例。")
    def features_progress(done, total):
        if progress: progress(f"正在编码训练帖 {done}/{total}", done/total * 0.68)

    vec = encoder.encoded_split(train_set.text.tolist(), features_progress)
    if progress: progress("正在拟合攻击语义和字符改写模型", 0.69)
    harm_head = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, solver="liblinear",
                              max_iter=350, random_state=42))
    harm_head.fit(vec, train_set.toxic)
    bundle = dict(review_versions=review.versions(records), version=uuid4().hex, revision=REV, features=FEATURE_VERSION, harm_head=harm_head,
                  form_head=fit_form(train_set), created=datetime.now().isoformat(timespec="seconds"),
                  train_n=len(train_set), dev_n=len(dev), train_families=int(train_set.family.nunique()),
                  train_positive=int(train_set.label.sum()), train_hash=signature(DATA/"train.csv"),
                  dev_hash=signature(DATA/"dev.csv"), seen=identities(pd.concat([train_set, dev])))
    if progress: progress("使用验证集选择门槛", 0.78)
    harm, disguise, _ = score_parts(encoder, bundle, dev.text.tolist(), cache=True)
    thresholds = choose_thresholds(dev.label, harm, disguise)
    bundle["cutoffs"] = thresholds
    bundle["dev_metrics"] = metrics(dev.label, (harm >= thresholds[0]) & (disguise >= thresholds[1]))
    HEAD.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HEAD.parent) as directory:
        staged = Path(directory) / HEAD.name
        joblib.dump(bundle, staged, compress=3)
        staged.replace(HEAD)
    if progress: progress("模型已保存", 1.0)
    return bundle


def save_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        staged = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def evaluate(encoder, bundle, progress=None):
    """独立测试只在模型和阈值确定后执行。每次结果用新目录保存，避免覆盖打开的 CSV。"""
    test = read_split("test")
    if any(keys & bundle["seen"][name] for name, keys in identities(test).items()):
        raise ValueError("测试集中有本轮训练或验证用过的编号、原帖或家族，不能计作独立测试。")
    predictions = infer(encoder, bundle, test.text.tolist(), cache=True, progress=progress)
    rows = []
    for r, p in zip(test.itertuples(), predictions, strict=True):
        gold, hit = r.label, p["hit"]
        rows.append({"编号":r.id, "原文":r.text, "参考原写":r.original, "类别":r.kind, "弱参考标签":gold,
                     "融合票":p["vote"], "命中":hit, "结果":("命中" if gold else "正确未命中") if gold==hit
                     else ("漏报" if gold else "误报"), "攻击分数":p["harm_score"], "改写分数":p["form_score"],
                     "模型候选位置":json.dumps(p["spans"]), "参考改写位置":r.spans, "来源":r.source})
    frame = pd.DataFrame(rows)
    report = dict(model=bundle["version"], test_hash=signature(DATA/"test.csv"),
                  created=datetime.now().isoformat(timespec="seconds"),
                  **metrics(test.label, frame["命中"]),
                  by_kind={k:metrics(g["弱参考标签"],g["命中"]) for k,g in frame.groupby("类别")})
    name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    RESULTS.mkdir(exist_ok=True)
    run = RESULTS / name
    run.mkdir()
    frame.to_csv(run/"test_predictions.csv", index=False, encoding="utf-8-sig")
    save_json(run/"metrics.json", report)
    save_json(LATEST, dict(folder=name, model=bundle["version"], test_hash=report["test_hash"]))
    return run


def current_result(bundle):
    if not LATEST.is_file():
        return None
    pointer = json.loads(LATEST.read_text(encoding="utf-8"))
    if pointer["model"] != bundle["version"] or pointer["test_hash"] != signature(DATA/"test.csv"):
        return None
    return RESULTS / pointer["folder"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="函数二独立训练、测试和单帖预测")
    parser.add_argument("action", choices=("train","test","predict"))
    parser.add_argument("text", nargs="?")
    args = parser.parse_args()
    prepare()
    engine = Encoder()
    if args.action == "train":
        state = train(engine)
        print(f"训练完成，设备 {engine.device}，训练 {state['train_n']} 条，验证 F1 {state['dev_metrics']['f1']:.4f}")
    else:
        state = joblib.load(HEAD)
        if args.action == "test":
            directory = evaluate(engine, state)
            print(directory)
            print((directory/"metrics.json").read_text(encoding="utf-8"))
        else:
            if not args.text:
                parser.error("predict 需要输入帖子正文")
            print(json.dumps(infer(engine, state, [args.text])[0], ensure_ascii=False))
