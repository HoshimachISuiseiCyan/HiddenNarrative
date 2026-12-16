"""单个函数的人工复核集。独立保存，重训时按原文匹配，原数据只读。"""
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "人工修正弱标签" / "reviews.sqlite3"


def identity(text):
    return sha256(text.encode("utf8")).hexdigest()


def database():
    DB.parent.mkdir(exist_ok=True, parents=True)
    conn = sqlite3.connect(DB, timeout=10)
    conn.execute("CREATE TABLE IF NOT EXISTS reviews (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    return conn


def read_all():
    if not DB.exists():
        return {}
    with closing(database()) as conn:
        return {key: json.loads(data) for key, data in conn.execute("SELECT key,payload FROM reviews")}


def versions(records):
    return {key: value["revision"] for key, value in records.items()}


def save(row, label, spans, *, number, toxic=None, expected=None, remove=False, confirmed=False):
    """同一正文只保留一个有效答案，防止两个窗口相互覆盖。"""
    text = row["text"]
    key = identity(text)
    if confirmed and (remove or expected is not None or label != row.get("weak")
                      or spans != row.get("weak_spans")):
        raise ValueError("只能原样确认尚未复核的弱标签。")
    if not remove:
        if label not in (0, 1) or not text.strip():
            raise ValueError("请选择明确标签并检查正文。")
        end = 0
        for start, stop in spans:
            if type(start) is not int or type(stop) is not int or not end <= start < stop <= len(text):
                raise ValueError("片段位置有重叠或超出原文。")
            end = stop
        if number == 1 and bool(label) != bool(spans):
            raise ValueError("请先选中直接侮辱片段。")
        if number == 2 and (toxic not in (0, 1) or label != int(bool(toxic and spans))):
            raise ValueError("变体攻击必须同时有攻击含义和改写片段。")
    with closing(database()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        old = conn.execute("SELECT payload FROM reviews WHERE key=?", (key,)).fetchone()
        previous = json.loads(old[0]) if old else {}
        if previous.get("revision") != expected:
            raise ValueError("该帖已在其他窗口更新，请刷新后再复核。")
        if remove:
            conn.execute("DELETE FROM reviews WHERE key=?", (key,))
            return
        record = dict(id=str(row["id"]), text=text, source=row["source"], label=int(label),
                      confirmed=confirmed, spans=spans, toxic=toxic, weak=previous.get("weak", row.get("weak")),
                      weak_spans=previous.get("weak_spans", row.get("weak_spans", [])),
                      time=datetime.now().isoformat(timespec="seconds"), revision=uuid4().hex)
        conn.execute("INSERT OR REPLACE INTO reviews VALUES(?,?)", (key, json.dumps(record, ensure_ascii=False)))


def check_source(records, texts, held, normalize):
    """外部替换数据后也不能把修正集里旧的评估帖混回训练。"""
    if not records:
        return
    allowed = {identity(text) for text in texts}
    blocked = {normalize(text) for text in held}
    for key, row in records.items():
        if key not in allowed or normalize(row["text"]) in blocked:
            raise ValueError(f"修正帖 {row['id']} 已离开原训练池或与评估集重合，请在人工修正页撤回。")


def promote(seed, pool, x, xp, records):
    """按原向量顺序取出已复核样本，移入种子；避免改一行就重新编码整个池。"""
    if not records:
        return seed, pool, x, xp
    import numpy as np
    import pandas as pd
    keys = pool.text.map(identity)
    selected = keys.isin(records)
    fixed = pool.loc[selected].copy()
    fixed["label"] = [records[k]["label"] for k in keys[selected]]
    return (pd.concat([seed, fixed], ignore_index=True), pool.loc[~selected].reset_index(drop=True),
            np.concatenate([x, xp[selected]]), xp[~selected])
