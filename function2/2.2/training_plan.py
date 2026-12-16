"""训练前的逐帖清单，同时作为训练器的唯一输入。"""
from collections import Counter
from hashlib import sha256
import json

import pool_weak
import review_store as review
from spans.model import DATA, read_posts, text_key, check_sets, valid_span

BASE, FIX, POOL, TEACHER = "人工与参考标注", "人工修正", "批量弱标签", "导入弱标签"
KINDS = (BASE, FIX, POOL, TEACHER)
# 预设的起始权重。训练时按验证结果选择，实际权重随训练清单保存。
WEAK_WEIGHT = 0.05


def teacher_rows(model):
    return read_posts(DATA / "weak", require_labels=True)


def build(model):
    train = read_posts(DATA / "train", require_labels=True)
    pool = read_posts(DATA / "unlabeled")
    test = read_posts(DATA / "test")
    dev = read_posts(DATA / "dev", require_labels=True)
    records = review.read_all()
    token, imported = pool_weak.snapshot()
    teacher = teacher_rows(model)
    check_sets(train, pool, teacher, dev, test)
    families = {r["text"]:r.get("family") for r in train+pool}
    allowed = {review.identity(r["text"]) for r in pool}
    review.check_source(records, [r["text"] for r in pool],
                        [r["text"] for r in train + dev + test], text_key)
    if imported.keys() - allowed:
        raise ValueError("转入的弱标签中有原帖已离开未标注池，请先核对数据文件。")
    blocked = {text_key(r["text"]) for r in dev + test}
    entries, used = [], {}

    def add(row, kind, skip=""):
        key = text_key(row["text"])
        vote = row.get("weak") if kind == POOL else int(bool(row["spans"]))
        spans = row["weak_spans"] if kind == POOL else row["spans"]
        if not key:
            skip = "规范化正文为空"
        elif key in blocked:
            skip = "与验证或测试集重合"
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
            if any(not valid_span(row["text"],a,b) for a,b in spans):
                raise ValueError(f"请检查谐音词边界 {row['id']}")
            end = 0
            for a,b in spans:
                if not end <= a < b <= len(row["text"]):
                    raise ValueError(f"帖子 {row['id']} 的片段无效。")
                end = b
        entry = dict(kind=kind, family=families.get(row["text"]), id=row["id"], text=row["text"], source=row["source"],
                     spans=spans, label=vote, skip=skip, weight=1.0 if kind in (BASE,FIX) else WEAK_WEIGHT)
        if row.get("expansions"):
            entry["expansions"] = {row["text"][a:b]: row["expansions"][row["text"][a:b]]
                                   for a,b in spans if row["text"][a:b] in row["expansions"]}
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
    plan = dict(dev=dev, test_count=sum(r['spans'] is not None for r in test), entries=entries, token=token, reviews=review.versions(records), teacher=teacher)
    plan["pool_count"] = len(pool)
    plan["with_original_votes"] = sum("votes" in r.get("upstream",{}) for r in train)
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


def missing(plan):
    entries = [r for r in plan["entries"] if not r["skip"]]
    if not entries:
        return "尚未导入训练材料。现在可以使用「检查帖子」，无需先准备数据。"
    if {r["label"] for r in entries} != {0,1}:
        return "训练需要正例和负例。"
    if {bool(r["spans"]) for r in plan["dev"]} != {False, True}:
        return "请保留包含正例和负例的验证集，用于选择候选门槛。"
    if not plan["test_count"]:
        return "还需要独立的带标注测试集。"
    return ""


def require_ready(plan):
    if problem := missing(plan):
        raise ValueError(problem)
