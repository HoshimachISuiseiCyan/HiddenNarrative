"""函数五的训练、推理和独立测试。测试标签只在计分阶段使用。"""
import os
# 限制 BLAS 初始线程数，避免低内存机器按全部核心预留工作区。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from datetime import datetime
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import joblib
import review_store as review
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from feature_cache import FEATURE
from prepare_data import ROOT, key, prepare, read

MODELS = ROOT/"models"/"runs"
CURRENT = ROOT/"models"/"current.json"


def load_encoder():
    # 浏览已有测试报告和数据时，不占用底座的内存。
    from encoder import Encoder
    return Encoder()


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        stage = Path(stream.name)
        json.dump(data, stream, ensure_ascii=False, indent=2)
    try:
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def current():
    run = json.loads(CURRENT.read_text(encoding="utf-8"))["run"]
    model = joblib.load(MODELS/run/"heads.joblib")
    if model["feature"] != FEATURE:
        raise ValueError("模型与当前编码器版本不匹配，请重新训练。")
    return model


def fit_head(x, y, weights=None):
    # 两版分类器使用相同正则与种子；伪标签对分类器的影响由权重控制。
    head = make_pipeline(StandardScaler(), LogisticRegression(C=0.008, max_iter=400,
                                                               solver="liblinear", random_state=42))
    # 种子反偏见例稀少，按有效类别频数的平方根补偿正例；伪标签仍只占 1/4 权重。
    y = np.asarray(y)
    weights = np.ones(len(y)) if weights is None else np.asarray(weights)
    ratio = weights[y == 0].sum() / weights[y == 1].sum()
    classifier_weights = weights * np.where(y == 1, np.sqrt(ratio), 1.0)
    head.fit(x, y, standardscaler__sample_weight=weights,
             logisticregression__sample_weight=classifier_weights)
    return head


def cutoff(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def measures(y, hit):
    y, hit = np.asarray(y,dtype=bool), np.asarray(hit,dtype=bool)
    tp, fp, fn, tn = map(int, [(y&hit).sum(), (~y&hit).sum(), (y&~hit).sum(), (~y&~hit).sum()])
    return dict(n=len(y), tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn), accuracy=(tp+tn)/max(1,len(y)),
                coverage=(tp+fp)/max(1,len(y)))


def train(engine):
    seed,pool,dev = (read(n) for n in ("train","unlabeled","dev"))
    records = review.read_all()
    if records:
        # 只检查测试集正文是否重合，不读取答案来训练或调参。
        held_texts = pd.read_csv(ROOT/"data"/"test.csv", usecols=["text"], dtype=str, keep_default_na=False)
        review.check_source(records, pool.text, held_texts.text, key)
    seen=set()
    for df in (seed,pool,dev):
        keys=set(df.text.map(key))
        if seen & keys:
            raise ValueError("训练、未标注池与验证集之间有重复正文")
        seen.update(keys)
    if seed.label.nunique()!=2 or dev.label.nunique()!=2:
        raise ValueError("训练集和验证集均需要正例与反例。")
    print(f"使用 {engine.device} 编码 {len(seed)} 条种子帖…", flush=True)
    x=engine.encode(seed.text.tolist(),cache=True)
    print(f"编码 {len(pool)} 条未标注帖…", flush=True)
    xp=engine.encode(pool.text.tolist(),cache=True)
    print(f"编码 {len(dev)} 条验证帖，训练分类头并选择投票门槛…", flush=True)
    xv=engine.encode(dev.text.tolist(),cache=True)
    seed, pool, x, xp = review.promote(seed, pool, x, xp, records)
    plain=fit_head(x,seed.label)
    lexical=make_pipeline(TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,
                                          max_features=50000,sublinear_tf=True),
                          LogisticRegression(C=3,class_weight="balanced",solver="liblinear",random_state=42))
    pseudo=pool[["id","text","source"]].copy()
    if len(pool):
        lexical.fit(seed.text,seed.label)
        a=plain.predict_proba(xp)[:,1]
        b=lexical.predict_proba(pool.text)[:,1]
        positive_cap=int(seed.label.sum())
        negative_cap=2*positive_cap
        pos=np.flatnonzero((a>=0.80)&(b>=0.70))
        neg=np.flatnonzero((a<=0.20)&(b<=0.30))
        pos=pos[np.argsort(-np.minimum(a,b)[pos],kind="stable")[:positive_cap]]
        neg=neg[np.argsort(np.maximum(a,b)[neg],kind="stable")[:negative_cap]]
        chosen=np.r_[pos,neg]
        labels=np.r_[np.ones(len(pos),dtype=int),np.zeros(len(neg),dtype=int)]
        pseudo["semantic_score"]=a
        pseudo["char_score"]=b
        pseudo=pseudo.iloc[chosen].copy()
        pseudo["pseudo_label"]=labels
        weak=fit_head(np.concatenate([x,xp[chosen]]),np.r_[seed.label,labels],
                      np.r_[np.ones(len(seed)),np.full(len(chosen),0.25)]) if len(chosen) else plain
    else:
        pseudo=pseudo.assign(semantic_score=[],char_score=[],pseudo_label=[])
        weak=plain
    run=datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid4().hex[:6]
    model=dict(review_versions=review.versions(records), run=run,feature=FEATURE, heads={"seed":plain,"weak":weak},cuts={},dev={},seen=seen,
               seed_n=len(seed),pool_n=len(pool),pos=int(pseudo.pseudo_label.sum()),
               neg=int(len(pseudo)-pseudo.pseudo_label.sum()))
    for name,head in model["heads"].items():
        scores=head.predict_proba(xv)[:,1]
        threshold=cutoff(dev.label,scores)
        model["cuts"][name]=threshold
        model["dev"][name]=measures(dev.label,scores>=threshold)
    directory=MODELS/run
    directory.mkdir(parents=True)
    pseudo.to_csv(directory/"pseudo_labels.csv",index=False,encoding="utf-8-sig")
    joblib.dump(model,directory/"heads.joblib",compress=3)
    publish(CURRENT,{"run":run})
    return model


def fusion_votes(hits):
    """第五张票方向与风险函数不同：检出反偏见投 0，未检出弃权 -1。"""
    return np.where(hits, 0, -1)


def predict(engine, model, texts, name="weak"):
    if not texts or any(not t.strip() for t in texts):
        raise ValueError("请输入非空正文。")
    scores=model["heads"][name].predict_proba(engine.encode(texts))[:,1]
    return scores, fusion_votes(scores>=model["cuts"][name])


def evaluate(engine,model):
    df=read("test")
    if df.empty or set(df.text.map(key)) & model["seen"]:
        raise ValueError("测试集为空或与本轮训练、未标注池、验证集重叠。")
    x=engine.encode(df.text.tolist(),cache=True)
    report={}
    for name,head in model["heads"].items():
        scores=head.predict_proba(x)[:,1]
        hit=scores>=model["cuts"][name]
        report[name]=measures(df.label,hit)
        df[name+"_score"]=scores
        df[name+"_vote"]=fusion_votes(hit)
    df["result"]=np.select([(df.label==1)&(df.weak_vote==0),(df.label==0)&(df.weak_vote==0),
                            (df.label==1)&(df.weak_vote==-1)],["命中","误报","漏报"],default="正确未命中")
    # 以真实反偏见样本为分母计召回；另列每个话题的误报数。
    report["by_topic"] = {str(topic): measures(rows.label, rows.weak_vote.eq(0))
                          for topic, rows in df.groupby("topic", dropna=False)}
    folder=ROOT/"results"/model["run"]/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid4().hex[:6])
    folder.mkdir(parents=True)
    df.to_csv(folder/"posts.csv",index=False,encoding="utf-8-sig")
    publish(folder/"metrics.json",report)
    publish(folder.parent/"latest.json",{"folder":folder.name,"test_hash":test_hash()})
    return report


def test_hash():
    from hashlib import sha256
    return sha256((ROOT/"data"/"test.csv").read_bytes()).hexdigest()


def result_dir(model):
    directory=ROOT/"results"/model["run"]
    if (directory/"latest.json").is_file():
        latest=json.loads((directory/"latest.json").read_text(encoding="utf-8"))
        if latest["test_hash"]==test_hash():
            return directory/latest["folder"]
    return None


if __name__=="__main__":
    p=argparse.ArgumentParser(description="独立训练或检查函数五")
    p.add_argument("action",choices=("train","test","predict"))
    p.add_argument("text",nargs="?")
    p.add_argument("--head", choices=("weak", "seed"), default="weak",
                   help="单帖预测使用的分类头，默认 weak（种子加伪标签）")
    args=p.parse_args()
    if args.action == "predict" and not (args.text or "").strip():
        p.error("predict 需要一条非空的帖子正文")
    if args.action == "train":
        prepare()
    engine=load_encoder()
    with threadpool_limits(limits=2, user_api="blas"):
        if args.action=="train":
            m=train(engine)
            print(engine.device,m["run"],m["pos"],m["neg"],m["dev"],flush=True)
        elif args.action=="test":
            print(json.dumps(evaluate(engine,current()),ensure_ascii=False,indent=2))
        else:
            model = current()
            scores, votes = predict(engine, model, [args.text], args.head)
            print(json.dumps({"text": args.text, "head": args.head, "score": float(scores[0]),
                              "threshold": model["cuts"][args.head], "vote": int(votes[0])},
                             ensure_ascii=False, indent=2))
