"""2.1 拼音首字母攻击分类。底座冻结，按候选学习上下文与字母组合。"""
import argparse
from collections import Counter
import json
from tempfile import TemporaryDirectory
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
from scipy.special import expit
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from features import Features, FORMAT, ROOT
from spans.model import DATA, read_posts, text_key, initials, LOW, HIGH, candidates
import training_plan as plans

HEAD=ROOT/"models"/"initial_attack.joblib"

# 对整串字母的依赖过大容易误伤同形技术代号。旧权重随分类头兼容读取。
INITIAL_SCALE=0.85

def attributes(t,a,b,scale=1.7):
    v=initials(t[a:b])
    raw=t[a:b]
    left,right=t[:a].rstrip(),t[b:].lstrip()
    f={"缩写="+v:scale, "长度="+str(len(v)):0.55, "仅缩写":int(not text_key(left+right)),
       "大写":int(raw.isupper())*.35, "分隔":int(len(raw)>len(v))*.3}
    for j in range(1,4):
        f["前"+left[-j:]]=.45
        f["后"+right[:j]]=.45
    for j in range(len(v)-1):
        f["双字"+v[j:j+2]]=.35
    return f

def matrix(texts,items,head,fit=False):
    dense=np.array([x[3] for x in items])
    if fit:
        head["initial_scale"]=INITIAL_SCALE
    scale=head.get("initial_scale",1.7)
    attrs=[attributes(texts[i],a,b,scale) for i,a,b,*_ in items]
    if fit:
        head["scaler"]=StandardScaler().fit(dense)
        head["dict"]=DictVectorizer().fit(attrs)
    blocks=np.split(head["scaler"].transform(dense),3,axis=1)
    vectors=[csr_matrix(normalize(z)*w) for z,w in zip(blocks,(2.7,2.3,2.0))]
    return hstack([*vectors,head["dict"].transform(attrs)],format="csr")

def threshold(raw,n,items,dev):
    scores=np.full(n,-np.inf)
    for (i,*_),z in zip(items,raw,strict=True):
        scores[i]=max(scores[i],z)
    y=np.array([bool(r["spans"]) for r in dev])
    if not y.any() or y.all():
        raise ValueError("验证集需要两种标签。")
    def measure(t):
        p=scores>=t
        tp=int((p&y).sum())
        return (float(2*tp/(p.sum()+y.sum())),float(tp/max(1,p.sum())),-abs(t))
    cuts=np.arange(-1.5,2.51,.1)
    cut=float(max(cuts,key=measure))
    return round(cut,4),measure(cut)[0]

class Detector:
    def __init__(self):
        self.features=Features()

    def train(self,plan=None,progress=None,publish=True):
        if plan is None:
            plan=plans.build(None)
        seeds,pseudo=plans.inputs(plan)
        rows=seeds+pseudo
        texts=[r["text"] for r in rows]
        items=self.features.extract(texts,progress)
        head={}
        if not items:
            raise ValueError("没有拼音首字母候选。")
        labels=np.array([int([a,b] in rows[i]["spans"]) for i,a,b,*_ in items])
        weights=np.array([1. if i<len(seeds) else plans.WEAK_WEIGHT for i,*_ in items])
        if len(set(labels))<2:
            raise ValueError("需要有攻击缩写和无攻击缩写的候选。")
        if progress:progress(80,f"拟合 {len(items)} 个候选，种子与复核权重 1，弱标签 {plans.WEAK_WEIGHT}")
        x=matrix(texts,items,head,True)
        head["classifier"]=LogisticRegression(C=1.5,solver="liblinear",max_iter=400,random_state=21).fit(x,labels,sample_weight=weights)
        dev=plan["dev"]
        dt=[r["text"] for r in dev]
        ds=self.features.extract(dt)
        if progress:progress(89,"在验证集选择门槛")
        if not ds:
            raise ValueError("验证集无首字母候选")
        cut,f1=threshold(head["classifier"].decision_function(matrix(dt,ds,head)),len(dev),ds,dev)
        # 只用于解释，不参与投票。仅聚合训练实际采用的配对样本，排除被纠正或覆盖的行。
        accepted={r["text"] for r in plan["entries"] if r["kind"]==plans.TEACHER and not r["skip"]}
        pairs=Counter((ab,term) for r in plan["teacher"] if r["text"] in accepted and r["spans"]
                      for ab,term in r.get("expansions",{}).items())
        head["restorations"]={}
        for (ab,term),count in pairs.most_common():
            head["restorations"].setdefault(ab,[]).append(term)
        positive_count=sum(bool(r["spans"]) for r in pseudo)
        bundle=dict(weak_weight=plans.WEAK_WEIGHT,head=head,revision=FORMAT,cut=cut,dev_f1=f1,dev_n=len(dt),review_versions=plan["reviews"],
                    pseudo_rows=pseudo,seed_count=len(seeds),pseudo_positive=positive_count,
                    pseudo_negative=len(pseudo)-positive_count,used_keys={text_key(t) for t in texts},
                    dev_keys={text_key(t) for t in dt},
                    families={r["family"] for r in plan["entries"]+dev if r.get("family") and not r.get("skip")},
                    seen_terms={initials(t[a:b]) for t in texts for a,b in candidates(t)},
                    training_counts=plans.counts(plan["entries"]),teacher_rows=plan["teacher"],
                    pool_token=plan["token"],pool_used=sum("pool_version" in r for r in pseudo),
                    training_digest=plan["digest"],candidates=len(items))
        if publish:
            with TemporaryDirectory(dir=HEAD.parent) as folder:
                dest=ROOT/folder/HEAD.name
                joblib.dump(bundle,dest)
                dest.replace(HEAD)
        return bundle

    def predict(self,texts,bundle):
        if bundle["revision"]!=FORMAT:
            raise ValueError("特征版本已变化，请重训。")
        head=bundle["head"]
        items=self.features.extract(texts)
        out=[dict(score=0.,spans=[],details=[]) for t in texts]
        if items:
            raw=head["classifier"].decision_function(matrix(texts,items,head))
            # 以验证集选择的决策边界为 0.75。0.25～0.75 供人工复核，不解释成概率。
            scores=expit(raw-bundle["cut"]+np.log(3))
            for (i,a,b,_,guesses),v in zip(items,scores,strict=True):
                p=out[i]
                p["score"]=max(p["score"],float(v))
                if v>=HIGH:p["spans"].append([a,b])
                p["details"].append({"缩写":texts[i][a:b],"位置":f"[{a}, {b})","配对参考":" / ".join(head["restorations"].get(initials(texts[i][a:b]),[])[:3]) or "—",
                                     "底座候选":" / ".join(guesses) if v>LOW else "保留原文",
                                     "片段分":round(float(v),4),"判断":"命中" if v>=HIGH else "未检出" if v<=LOW else "待复核"})
        for p in out:
            p["vote"]=1 if p["spans"] else 0 if p["score"]<=LOW else -1
            p["fusion_vote"]=1 if p["vote"]==1 else -1
        return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["train","test","predict","pool"])
    parser.add_argument("text",nargs="*")
    args=parser.parse_args()
    if args.task=="train":
        import training_job as jobs
        from time import sleep
        job=jobs.start(jobs.version(),plans.build(None)["digest"])
        last=None
        while True:
            state=jobs.status()
            if state["text"]!=last:print(state["text"],flush=True)
            last=state["text"]
            if state["state"]!="running":break
            sleep(1)
        if state["state"]!="done":raise SystemExit(1)
    else:
        model=joblib.load(HEAD)
        if args.task=="test":
            import review_data
            print(json.dumps(review_data.first_test(model)[1],ensure_ascii=False,indent=2))
        elif args.task=="pool":
            import pool_scores,review_data as r
            v=r.current_version()
            fp=r.cache_key("unlabeled",model)
            data=pool_scores.predict_pool(Detector(),model,r.material("unlabeled"),v,fp,lambda *_:None,
                lambda: v==r.current_version() and fp==r.cache_key("unlabeled",model))
            print(Counter(pool_scores.group(p["score"]) for p in data["predictions"]))
        else:
            if not args.text:parser.error("请输入正文")
            print(json.dumps(Detector().predict(args.text,model),ensure_ascii=False,indent=2))
