"""函数 2.2 单帖识别与可选的候选训练。投稿时只需要正文。"""
import argparse
import json
import re
from time import sleep

from features import FORMAT, ROOT, hints_for, fit
from inference import restore, verify
from phonetics import compare
from spans.model import HAN, HIGH, LOW, read_posts, text_key, valid_span
import training_plan as plans

HEAD = ROOT / "models" / "homophone_attack.joblib"
WINDOW, OVERLAP = 112, 24


def base_model():
    return dict(revision=FORMAT, used_keys=set(), dev_keys=set(), families=set(),
                seen_terms=set(), review_versions={}, training_counts={},
                pseudo_positive=0, pseudo_negative=0)


def windows(text):
    start = 0
    while start < len(text):
        end = min(len(text), start+WINDOW)
        yield start,text[start:end]
        if end == len(text):
            return
        start = end-OVERLAP


def locate(text, model):
    # 从原文精确回查所有出现位置。重叠窗口里重复提出的同一解释只判一次。
    pairs = set()
    rejected = []
    for offset,chunk in windows(text):
        if not HAN.search(chunk):
            continue
        proposals = restore(chunk,hints_for(chunk,model))
        for prop in proposals:
            raw, normal = prop["raw"], prop["normal"]
            if raw == normal or not raw or raw not in chunk:
                continue
            ok,kind,reading = compare(raw,normal)
            if not ok:
                rejected.append({"原词":raw,"还原":normal,"排除原因":kind})
                continue
            for m in re.finditer(re.escape(raw),chunk):
                a, b = offset+m.start(),offset+m.end()
                if valid_span(text,a,b):
                    pairs.add((a,b,normal,kind,reading))
    return sorted(pairs),rejected


def inspect(text,model):
    if not isinstance(text,str) or not text.strip():
        raise ValueError("请输入非空正文。")
    if model.get("head",{}).get("policy")=="context-v2":
        from learning import inspect as inspect_trained
        return inspect_trained(text,model["head"])
    pairs,rejected = locate(text,model)
    details = []
    for a,b,normal,kind,reading in pairs:
        offset = max(a-96,0)
        context = text[offset:b+96]
        usage,score,note = verify(context,a-offset,b-offset,normal)
        if usage=="攻击" and score is not None and score>=HIGH:
            status = "命中"
        elif usage in ("正常","引用") and score is not None and score<=LOW:
            status = "未检出"
        else:
            status = "待复核"
        details.append({"原词":text[a:b],"还原":normal,"位置":f"[{a}, {b})",
                        "读音关系":kind,"变化字读音":reading,"作者用法":usage,
                        "片段分":score,"判断":status,"核对":note,"span":[a,b]})

    # 对同一位置不挑最冒犯的解读。高分解释不唯一时留给人工复核。
    hits = [r for r in details if r["判断"]=="命中"]
    for item in hits:
        a,b = item["span"]
        if any(x is not item and x["span"][0]<b and a<x["span"][1] for x in hits):
            item.update(判断="待复核",核对="重叠解释冲突")
    spans = [r["span"] for r in details if r["判断"]=="命中"]
    uncertain = any(r["判断"]=="待复核" for r in details)
    vote = 1 if spans else -1 if uncertain else 0
    scores = [r["片段分"] for r in details if r["片段分"] is not None]
    return dict(vote=vote,fusion_vote=1 if vote==1 else -1,spans=spans,
                score=max(scores,default=None),details=details,rejected=rejected)


class Detector:
    def predict(self,texts,bundle=None):
        model = bundle if bundle is not None else base_model()
        legacy="9c901bc5bb38191c310a47ad51a9c6122912442c974214f9a5a9be77e2afd837"
        if model["revision"] != FORMAT and model["revision"] != legacy:
            raise ValueError("特征或底座版本已变更，请重训候选模型。")
        return [inspect(text,model) for text in texts]

    def train(self,plan,progress=None,publish=False):
        if publish:
            raise ValueError("请通过训练任务验证后发布。")
        plans.require_ready(plan)
        entries = [r for r in plan["entries"] if not r["skip"]]
        seeds,pseudo = plans.inputs(plan)
        dev = plan["dev"]
        if any(r.get("expansions") for r in entries):
            from learning import train
            head,n,cut,f1 = train(entries,dev,progress)
        else:
            head,n,cut,f1 = fit(entries,dev,progress)
        positive = sum(bool(r["spans"]) for r in pseudo)
        return dict(head=head,revision=FORMAT,cut=cut,dev_f1=f1,dev_n=len(dev),
                    candidates=n,weak_weight=head.get("weak_weight",plans.WEAK_WEIGHT),
                    review_versions=plan["reviews"],pseudo_rows=pseudo,seed_count=len(seeds),
                    pseudo_positive=positive,pseudo_negative=len(pseudo)-positive,
                    used_keys={text_key(r["text"]) for r in entries},
                    dev_keys={text_key(r["text"]) for r in dev},
                    families={r["family"] for r in entries+dev if r.get("family")},
                    seen_terms={r["text"][a:b] for r in entries for a,b in r["spans"]},
                    training_counts=plans.counts(plan["entries"]), pool_token=plan["token"],
                    pool_used=sum("pool_version" in r for r in pseudo),training_digest=plan["digest"])


def main():
    import joblib
    import training_job as jobs
    parser = argparse.ArgumentParser(description="汉字谐音与近音攻击")
    parser.add_argument("task",choices=["train","test","predict","pool"])
    parser.add_argument("text",nargs="*")
    args = parser.parse_args()
    model = joblib.load(HEAD) if HEAD.is_file() else base_model()
    if args.task == "predict":
        if not args.text:
            parser.error("请输入正文")
        print(json.dumps(Detector().predict(args.text,model),ensure_ascii=False,indent=2))
        return
    if args.task == "train":
        plan = plans.build(model)
        plans.require_ready(plan)
        run = jobs.start(jobs.version(),plan["digest"])
        last = None
        while True:
            state = jobs.status()
            if state["run"] != run:
                raise RuntimeError("任务记录已更新，请查看训练清单。")
            if state["text"] != last:
                print(state["text"],flush=True)
                last = state["text"]
            if state["state"]!="running":
                break
            sleep(1)
        if state["state"]!="done":
            raise SystemExit(1)
        return
    import review_data as r
    if args.task=="test":
        metrics = r.first_test(model)[1]
        print(json.dumps(metrics,ensure_ascii=False,indent=2) if metrics else "尚无可计分的测试数据。")
    else:
        import pool_scores
        from collections import Counter
        rows = r.material("unlabeled")
        if not rows:
            print("未标注池为空。")
            return
        version = jobs.version()
        fp = r.cache_key("unlabeled",model)
        data = pool_scores.predict_pool(Detector(),model,rows,version,fp,lambda *_:None,
            lambda: version==jobs.version() and fp==r.cache_key("unlabeled",model))
        print(Counter(pool_scores.group(p["score"],p["vote"]) for p in data["predictions"]))


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError) as exc:
        raise SystemExit(str(exc))
