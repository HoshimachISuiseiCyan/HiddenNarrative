"""模型弱标签单独持久化。原始池、教师快照和人工答案相互独立。"""
from contextlib import closing
import json
import sqlite3
from uuid import uuid4

from spans.model import DATA, text_key, read_posts
from review_store import identity
from pool_scores import group

DB = DATA / "模型弱标签" / "pool.sqlite3"


def token():
    if not DB.exists():
        return ""
    with closing(sqlite3.connect(DB, timeout=15)) as conn:
        row = conn.execute("SELECT token FROM batches").fetchone()
        return row[0] if row else ""


def snapshot():
    if not DB.exists():
        return "", {}
    with closing(sqlite3.connect(DB, timeout=15)) as conn:
        conn.execute("BEGIN")
        tag = conn.execute("SELECT token FROM batches").fetchone()
        return (tag[0] if tag else "",
                {k: json.loads(v) for k, v in conn.execute("SELECT key,payload FROM labels")})


def transfer(rows, version, time, records, expected):
    """同一原文只保留一份自动判断。过期窗口不能覆盖其他窗口的新结果。"""
    values = {}
    for row in rows:
        key = identity(row["text"])
        if key in records:
            continue
        p = row["prediction"]
        vote = p["vote"]
        if vote not in (-1, 0, 1) or (vote == 1 and not p["spans"]):
            raise ValueError("模型票或正例片段无效，请重新预测。")
        data = dict(version=version, time=time, score=p["score"], vote=vote,
                    spans=p["spans"] if vote == 1 else [])
        values[key] = json.dumps(data)
    if not values:
        return 0
    DB.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DB, timeout=15)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS labels(key TEXT PRIMARY KEY,payload TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS batches(token TEXT NOT NULL)")
        prior = conn.execute("SELECT token FROM batches").fetchone()
        if (prior[0] if prior else "") != expected:
            raise ValueError("另一个窗口更新了弱标签，请刷新后再操作。")
        conn.executemany("INSERT OR REPLACE INTO labels VALUES(?,?)", values.items())
        conn.execute("DELETE FROM batches")
        conn.execute("INSERT INTO batches VALUES(?)", (uuid4().hex,))
    return len(values)


def decorate(pool, imported):
    for row in pool:
        pred = imported.get(identity(row["text"]))
        if pred is None:
            continue
        yield dict(row, weak=pred["vote"], label=pred["vote"], spans=[],
                   weak_spans=pred["spans"], pool_group=group(pred["score"]),
                   pool_score=pred["score"], pool_version=pred["version"], pool_time=pred["time"])


def merge_rows(teacher, pool, imported):
    """列表按原文展示，训练时再按规范化正文去重。"""
    additions = list(decorate(pool, imported))
    replaced = {text_key(r["text"]) for r in additions}
    return additions + [r for r in teacher if text_key(r["text"]) not in replaced]


def training_rows(seeds, teacher, imported, directory):
    # 先留出种子、人工复核和测试正文。模型弃权也要阻止教师重新补成负例。
    blocked = {text_key(r["text"]) for r in seeds + read_posts(directory / "test")}
    blocked.add("")
    candidates = {}
    if imported:
        for row in decorate(read_posts(directory / "unlabeled"), imported):
            key = text_key(row["text"])
            if key in blocked:
                continue
            previous = candidates.setdefault(key, row)
            if previous is not None and previous["weak"] != row["weak"]:
                candidates[key] = None
    pseudo = []
    for row in candidates.values():
        if row is not None and row["weak"] != -1:
            pseudo.append(dict(id=row["id"], text=row["text"], source=row["source"],
                               spans=row["weak_spans"], pool_version=row["pool_version"]))
    blocked.update(candidates)
    for row in teacher:
        key = text_key(row["text"])
        if key not in blocked:
            pseudo.append(row)
            blocked.add(key)
    return pseudo

