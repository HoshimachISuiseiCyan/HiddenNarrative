"""各函数独立读取本地训练、验证与评估材料，统一为浏览器所用的字段。"""
from hashlib import sha256
import json
from uuid import uuid4

import joblib
import pandas as pd
import streamlit as st
from collections import Counter

import detector as d
import pool_weak
import review_store as store

ROOT = store.ROOT
DATA = ROOT / "data"
NUMBER = "2.1"
TITLE = "拼音首字母缩写攻击"
EXAMPLES = {"缩写攻击":"你就是个fw，什么都不会做。","正常缩写":"这个FW文件校验失败。","劝阻":"不要用sb骂别人。","多段缩写":"你们两个，一个sb一个fw。"}

def signature(paths):
    digest = sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()



def files(split):
    return list((DATA / split).glob("*.jsonl"))

@st.cache_resource(max_entries=1)
def full_engine(code_version):
    return d.Detector()

def engine():
    return full_engine(signature([ROOT/name for name in ("detector.py","features.py","training_plan.py","spans/model.py")]))

@st.cache_resource(max_entries=2)
def load_model(version):
    return joblib.load(d.HEAD)

def current_version():
    return signature([d.HEAD]) if d.HEAD.exists() else ""

def material(split):
    rows=d.read_posts(DATA/split)
    for row in rows:
        row["label"]=None if row["spans"] is None else int(bool(row["spans"]))
    return rows

def weak_rows(model):
    teacher=[dict(r,weak=r["label"],weak_spans=r["spans"],spans=[]) for r in material("weak")]
    _,imported=pool_weak.snapshot()
    return pool_weak.merge_rows(teacher,material("unlabeled"),imported) if imported else teacher

def inspected(model,texts):
    return engine().predict(texts,model)

@st.cache_data(max_entries=100)
def predictions(version,texts):
    return inspected(load_model(version),list(texts))

def cache_key(split,model):
    if split=="weak":
        return signature(files("weak")+files("unlabeled"))+pool_weak.token()
    return signature(files(split))

@st.cache_data(max_entries=8)
def dataset(version,split,fingerprint):
    if split=="test":
        return first_test(load_model(version))
    if split=="weak":
        return weak_rows(load_model(version)), {}
    return material(split), {}

def stats(rows):
    cnt=Counter(r["result"] for r in rows)
    tp,fp,fn,tn=[cnt[k] for k in ("命中","误报","漏报","正确未命中")]
    return dict(n=tp+fp+fn+tn,tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),accuracy=(tp+tn)/max(1,tp+fp+fn+tn),
                abstain=sum(r["prediction"]["vote"]==-1 and r["result"]!="未计分" for r in rows))

def first_test(model):
    from spans.model import evaluate, text_key
    rows=material("test")
    if not rows:return [],{}
    blocked=model["used_keys"]|model["dev_keys"]
    if any(text_key(r["text"]) in blocked or
           r.get("family") in model["families"] for r in rows):
        raise ValueError("测试原文或家族与训练、验证材料重合。")
    pred=inspected(model,[r["text"] for r in rows])
    seen=set()
    for row,p in zip(rows,pred,strict=True):
        k=text_key(row["text"])
        row["prediction"]=p
        if k in seen or row["label"] is None:
            row["result"]="未计分"
            continue
        seen.add(k)
        row["result"]=("命中" if row["label"] else "误报") if p["vote"]==1 else ("漏报" if row["label"] else "正确未命中")
    groups={s:stats([r for r in rows if r["source"]==s]) for s in sorted({r["source"] for r in rows})}
    return rows,dict(stats(rows),spans=evaluate(rows,pred,model),groups=groups)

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
