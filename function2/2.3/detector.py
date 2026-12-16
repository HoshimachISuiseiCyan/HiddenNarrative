"""函数 2.3 独立检查、训练、评估和未标注池预测入口。"""
import argparse
import json
from time import sleep

from features import FORMAT, ROOT, attributes, decision, evidence, fit
from inference import ROLES
from spans.model import candidates, name_of, read_posts, text_key
import training_plan as plans

HEAD = ROOT / "models" / "emoji_attack.joblib"


def base_model():
    return dict(revision=FORMAT, used_keys=set(), dev_keys=set(), families=set(), source_keys=set(),
                seen_terms=set(), review_versions={}, training_counts={},
                pseudo_positive=0, pseudo_negative=0)


def inspect(text, model):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入非空正文。")
    positions = list(candidates(text))
    items = [evidence(text, *pos) for pos in positions]
    head = model.get("head")
    learned = [None] * len(items)
    cut, alpha = None, 1.
    if head and items:
        fields = [attributes(text, pos, item) for pos, item in zip(positions, items)]
        matrix = head["mapper"].transform(fields)
        learned = head["clf"].predict_proba(matrix)[:, 1].tolist()
        cut, alpha = head["selected"]["cut"], head["selected"]["alpha"]
    details = []
    for (a, b), item, train_score in zip(positions, items, learned, strict=True):
        score = alpha * item["score"] + (1.-alpha) * (train_score or 0.)
        status = decision(item, score, cut)
        details.append({"原词":text[a:b], "图标名称":name_of(text[a:b]), "还原":item["word"] or "—",
                        "位置":f"[{a}, {b})", "作者用法":ROLES[item["role"]], "底座分":item["score"],
                        "训练分":train_score, "片段分":score, "判断":status, "核对":item["note"], "span":[a,b]})
    spans = [r["span"] for r in details if r["判断"] == "命中"]
    uncertain = any(r["判断"] == "待复核" for r in details)
    vote = 1 if spans else -1 if uncertain else 0
    return dict(vote=vote, fusion_vote=1 if vote == 1 else -1, spans=spans,
                score=max((r["片段分"] for r in details), default=None), details=details, rejected=[])


class Detector:
    def predict(self, texts, bundle=None):
        model = bundle if bundle is not None else base_model()
        if model["revision"] != FORMAT:
            raise ValueError("表情识别或底座版本已变更，请重训片段分类器。")
        return [inspect(text, model) for text in texts]

    def train(self,plan,progress=None,publish=False):
        if publish:
            raise ValueError("请通过训练任务验证后发布。")
        plans.require_ready(plan)
        entries = [r for r in plan["entries"] if not r["skip"]]
        seeds,pseudo = plans.inputs(plan)
        dev = plan["dev"]
        head,n,cut,f1 = fit(entries,dev,progress)
        positive = sum(bool(r["spans"]) for r in pseudo)
        return dict(head=head,revision=FORMAT,cut=cut,dev_f1=f1,dev_n=len(dev),
                    source_keys=set(plan["source_keys"]),candidates=n,weak_weight=head.get("weak_weight",plans.WEAK_WEIGHT),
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
    parser = argparse.ArgumentParser(description="表情替换攻击")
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
