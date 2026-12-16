"""训练前的逐帖清单，同时作为训练器的唯一输入。"""
from collections import Counter
from hashlib import sha256
import json

import pool_weak
import review_store as review
from spans.model import DATA, prepare_training, read_posts, text_key

BASE, FIX, POOL, TEACHER = "人工与参考标注", "人工修正", "批量弱标签", "教师弱标签"
KINDS = (BASE, FIX, POOL, TEACHER)


def teacher_rows(model):
    if model is None or "pseudo_rows" not in model:
        _, pos, neg, _ = prepare_training(DATA)
        return pos + neg
    return model.get("teacher_rows", [r for r in model["pseudo_rows"] if "pool_version" not in r])


def build(model):
    train = read_posts(DATA / "train", require_labels=True)
    pool = read_posts(DATA / "unlabeled")
    test = read_posts(DATA / "test")
    records = review.read_all()
    token, imported = pool_weak.snapshot()
    teacher = teacher_rows(model)
    allowed = {review.identity(r["text"]) for r in pool}
    review.check_source(records, [r["text"] for r in pool],
                        [r["text"] for r in train + test], text_key)
    if imported.keys() - allowed:
        raise ValueError("转入的弱标签中有原帖已离开未标注池，请先核对数据文件。")
    blocked = {text_key(r["text"]) for r in test}
    entries, used = [], {}

    def add(row, kind, skip=""):
        key = text_key(row["text"])
        vote = row.get("weak") if kind == POOL else int(bool(row["spans"]))
        spans = row["weak_spans"] if kind == POOL else row["spans"]
        if not key:
            skip = "规范化正文为空"
        elif key in blocked:
            skip = "与测试集重合"
        elif key in used:
            old = used[key]
            if kind in (BASE, FIX) and (old["text"] != row["text"] or old["spans"] != spans):
                raise ValueError(f"人工标注规范化后冲突，请检查 {old['id']} 与 {row['id']}。")
            skip = "人工修正优先" if old["kind"] == FIX else "与已选正文重复"
        elif vote == -1:
            skip = "模型弃权"
        if not skip:
            if vote not in (0, 1) or bool(spans) != bool(vote):
                raise ValueError(f"帖子 {row['id']} 的标签和片段不一致。")
            end = 0
            for a,b in spans:
                if not end <= a < b <= len(row["text"]):
                    raise ValueError(f"帖子 {row['id']} 的片段无效。")
                end = b
        entry = dict(kind=kind, id=row["id"], text=row["text"], source=row["source"],
                     spans=spans, label=vote, skip=skip, weight=1.0 if kind in (BASE,FIX) else 0.2)
        if kind == POOL:
            entry.update(pool_version=row["pool_version"], pool_group=row["pool_group"])
        entries.append(entry)
        if not skip:
            used[key] = entry

    for r in train:
        add(r, BASE)
    for r in records.values():
        add(r, FIX)
    batch = list(pool_weak.decorate(pool, imported))
    votes = {}
    for r in batch:
        votes.setdefault(text_key(r["text"]), set()).add(r["weak"])
    for r in batch:
        add(r, POOL, "重复正文判断冲突" if len(votes[text_key(r["text"])]) > 1 else "")
    for r in teacher:
        # 已转入的原文在弱标签页只出现一次，弃权时也不要回退到教师标签。
        if text_key(r["text"]) not in votes:
            add(r, TEACHER, "" if review.identity(r["text"]) in allowed else "原帖已离开未标注池")
    plan = dict(entries=entries, token=token, reviews=review.versions(records), teacher=teacher)
    plan["digest"] = sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return plan


def counts(entries):
    return dict(Counter(r["kind"] for r in entries if not r["skip"]))


def inputs(plan):
    selected = [r for r in plan["entries"] if not r["skip"]]
    def sample(r):
        row = {k:r[k] for k in ("id", "text", "source", "spans")}
        if r["kind"] == POOL:
            row["pool_version"] = r["pool_version"]
        return row
    return ([sample(r) for r in selected if r["kind"] in (BASE, FIX)],
            [sample(r) for r in selected if r["kind"] in (TEACHER, POOL)])

