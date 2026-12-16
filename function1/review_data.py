"""各函数独立读取本地训练、验证与评估材料，统一为浏览器所用的字段。"""
from hashlib import sha256
import json
from uuid import uuid4

import joblib
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

import detector as d
import pool_weak
import review_store as store

ROOT = store.ROOT
DATA = ROOT / "data"
NUMBER = 1
TITLE = "直接侮辱"
TARGET = TITLE
EXAMPLES = {'直接侮辱': '你这个笨蛋，连题目都没看。', '普通批评': '这个方案缺少数据，我建议重新核算。'}


def signature(paths):
    digest = sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def files(split):
    if NUMBER == 1:
        return list((DATA / split).glob("*.jsonl"))
    return [DATA / (split + ".csv")]


@st.cache_resource(max_entries=1)
def full_engine(code_version=""):
    if NUMBER == 1:
        return d.Detector()
    return d.load_encoder() if NUMBER == 5 else d.Encoder()


def engine():
    if NUMBER < 3:
        return full_engine(signature([ROOT / "detector.py", ROOT / "training_plan.py", ROOT / "pool_weak.py"]))
    from feature_cache import CachedEncoder
    return CachedEncoder(full_engine)


@st.cache_resource(max_entries=2)
def load_model(version):
    if NUMBER <= 2:
        return joblib.load(d.HEAD)
    return d.current()


def current_version():
    if NUMBER <= 2:
        return signature([d.HEAD]) if d.HEAD.exists() else ""
    return json.loads(d.CURRENT.read_text(encoding="utf8"))["run"] if d.CURRENT.exists() else ""


def material(split):
    if NUMBER == 1:
        rows = d.read_posts(DATA / split)
        for row in rows:
            row["label"] = None if row["spans"] is None else int(bool(row["spans"]))
        return rows
    if NUMBER == 2:
        rows = d.read_split(split).to_dict("records")
        for row in rows:
            row["weak_spans"] = json.loads(row["spans"])
            row["weak"] = row["label"]
            row["spans"] = []
        return rows
    return d.read(split).to_dict("records")


def weak_rows(model):
    if NUMBER == 1:
        rows = model.get("teacher_rows", model.get("pseudo_rows"))
        if rows is None:
            # 旧分类头没有训练时的片段快照。仅复用与当前材料、教师代码一致的候选。
            preview = ROOT / "corpora" / "expansion_v1" / "weak_preview.json"
            if preview.is_file() and preview.stat().st_size:
                cached = json.loads(preview.read_text(encoding="utf8"))
                if (cached["input_sha256"] == signature(files("train") + files("unlabeled"))
                        and cached["teacher_sha256"] == sha256((ROOT/"spans/model.py").read_bytes()).hexdigest()):
                    rows = cached["rows"]
            if rows is None:
                from spans.model import prepare_training
                _, positive, negative, _ = prepare_training(DATA)
                rows = positive + negative
        teacher = [dict(r, weak=int(bool(r["spans"])), weak_spans=r["spans"], spans=[],
                        label=int(bool(r["spans"]))) for r in rows]
        _, imported = pool_weak.snapshot()
        return pool_weak.merge_rows(teacher, material("unlabeled"), imported) if imported else teacher
    if NUMBER == 2:
        return material("train")
    path = d.MODELS / model["run"] / "pseudo_labels.csv"
    rows = pd.read_csv(path, dtype={"id": str}, keep_default_na=False).to_dict("records")
    return [dict(r, label=int(r["pseudo_label"]), weak=int(r["pseudo_label"])) for r in rows]


def inspected(model, texts, head="weak"):
    if NUMBER == 1:
        return engine().predict(texts, model)
    if NUMBER == 2:
        return d.infer(engine(), model, texts)
    scores, votes = d.predict(engine(), model, texts, head)
    return [dict(score=float(score), vote=int(vote), spans=[]) for score, vote in zip(scores, votes)]


@st.cache_data(max_entries=100)
def predictions(version, texts, head="weak"):
    return inspected(load_model(version), list(texts), head)


@st.cache_data(max_entries=64)
def attribution(version, text, head, score):
    """用短块遮挡得到近似证据，整帖模型本身没有训练词级边界。"""
    size = max(2, (len(text)+11)//12)
    ranges = [(a, min(len(text), a+size)) for a in range(0, len(text), size)]
    masked = [text[:a]+"[MASK]"+text[b:] for a, b in ranges]
    results = inspected(load_model(version), masked, head)
    best = min(range(len(results)), key=lambda i: results[i]["score"])
    drop = score - results[best]["score"]
    return ([ranges[best]] if drop > 0 else []), drop


def evaluate(model):
    if NUMBER == 1:
        return
    d.evaluate(engine(), model)


def train_model():
    with threadpool_limits(limits=2, user_api="blas"):
        if NUMBER == 1:
            return engine().train()
        model = d.train(engine())
        evaluate(model)
        return model


def first_test(model):
    from spans.model import evaluate as span_metrics, text_key
    rows = material("test")
    if not rows:
        return [], {}
    predicted = inspected(model, [r["text"] for r in rows])
    stats = span_metrics(rows, predicted, model)
    seen = set(model["used_keys"])
    counts = dict(tp=0, fp=0, fn=0, tn=0)
    for row, result in zip(rows, predicted):
        row["prediction"] = result
        code = text_key(row["text"])
        if row["label"] is None or code in seen:
            row["result"] = "未计分"
            continue
        seen.add(code)
        positive = row["label"] == 1
        hit = result["vote"] == 1
        outcome = ("tp" if positive else "fp") if hit else ("fn" if positive else "tn")
        counts[outcome] += 1
        row["result"] = {"tp":"命中", "fp":"误报", "fn":"漏报", "tn":"正确未命中"}[outcome]
    tp, fp, fn, tn = counts.values()
    n = sum(counts.values())
    return rows, dict(counts, n=n, precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                      f1=2*tp/max(1,2*tp+fp+fn), accuracy=(tp+tn)/max(1,n),
                      coverage=(tp+fp)/max(1,n), spans=stats)


def report_folder(model):
    if NUMBER == 1:
        return None
    return d.current_result(model) if NUMBER == 2 else d.result_dir(model)


def test_data(model):
    if NUMBER == 1:
        return first_test(model)
    folder = report_folder(model)
    rows = material("test")
    if not folder:
        return rows, {}
    report = json.loads((folder/"metrics.json").read_text(encoding="utf8"))
    if NUMBER == 2:
        frame = pd.read_csv(folder/"test_predictions.csv", dtype={"编号":str}, keep_default_na=False)
        for row, p in zip(rows, frame.to_dict("records"), strict=True):
            row["result"] = p["结果"]
            row["prediction"] = dict(spans=json.loads(p["模型候选位置"]), vote=p["融合票"],
                                     harm_score=p["攻击分数"], form_score=p["改写分数"])
        return rows, report
    frame = pd.read_csv(folder/"posts.csv", dtype={"id":str}, keep_default_na=False)
    for row, p in zip(rows, frame.to_dict("records"), strict=True):
        row.update(result=p["result"], seed_vote=p["seed_vote"], seed_score=p["seed_score"])
        row["prediction"] = dict(vote=p["weak_vote"], score=p["weak_score"], spans=[])
    return rows, dict(report["weak"], details=report)


def cache_key(split, model):
    if split == "weak" and NUMBER >= 3:
        return signature([d.MODELS / model["run"] / "pseudo_labels.csv"])
    if split == "weak" and NUMBER == 1:
        return signature(files("train") + files("unlabeled")) + pool_weak.token()
    if split == "base":
        return signature([DATA / "source/ToxiCloakCN/base_data.tsv"])
    key = signature(files("train" if split == "weak" else split))
    if split == "test" and NUMBER != 1:
        key += str(report_folder(model))
    return key


@st.cache_data(max_entries=7)
def dataset(version, split, fingerprint):
    model = load_model(version)
    if split == "test":
        return test_data(model)
    if split == "weak":
        rows = weak_rows(model)
    elif split == "base":
        rows = None
    else:
        rows = material(split)
    if NUMBER >= 3 and rows:
        from feature_cache import cache_path
        import numpy as np
        # 伪标签是当前未标注池的子集，按原文找向量，不依赖行号或参考标签。
        source = material("unlabeled") if split=="weak" else rows
        texts = [r["text"] for r in source]
        path = cache_path(texts)
        index = {text:i for i,text in enumerate(texts)}
        if path.exists() and all(r["text"] in index for r in rows):
            features = np.load(path, mmap_mode="r", allow_pickle=False)
            positions = [index[r["text"]] for r in rows]
            scores = model["heads"]["weak"].predict_proba(features[positions])[:,1]
            for row, score in zip(rows, scores):
                vote = (0 if NUMBER==5 else 1) if score >= model["cuts"]["weak"] else -1
                row["prediction"] = dict(score=float(score),vote=vote,spans=[])
    if split == "base":
        path = DATA / "source/ToxiCloakCN/base_data.tsv"
        frame = pd.read_csv(path, sep="\t", keep_default_na=False)
        return [dict(text=r.content, label=int(r.toxic), id=str(i), source="ToxiCloakCN/base_data.tsv")
                for i, r in enumerate(frame.itertuples())], {}
    return rows, {}


def save_history(version, metrics, test_key, model):
    """历史只比较同一测试文件上的不同模型。"""
    folder = ROOT / "results" / "复核训练记录"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (version+"-"+test_key+".json")
    if not path.exists():
        row = {k: metrics[k] for k in ("precision","recall","f1","tp","fp","fn","tn","accuracy")}
        row.update(version=version, reviewed=len(model.get("review_versions", {})))
        stage = folder / (uuid4().hex+".tmp")
        stage.write_text(json.dumps(row), encoding="utf8")
        stage.replace(path)
    paths = sorted(folder.glob("*-"+test_key+".json"), key=lambda f: f.stat().st_mtime_ns, reverse=True)
    return [json.loads(p.read_text(encoding="utf8")) for p in paths]
