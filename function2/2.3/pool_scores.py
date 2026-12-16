"""函数 2.3 未标注池的批量预测。缓存与模型、未标注文件同时绑定。"""
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4


CACHE = Path(__file__).resolve().parent / "cache" / "pool_scores.json"
GROUPS = ("高置信正例", "高置信负例", "中置信正例", "中置信负例", "低置信待复核", "没有候选")


def group(score,vote):
    if vote == -1:
        return GROUPS[4]
    if score is None:
        return GROUPS[5]
    if vote == 1:
        return GROUPS[0] if score >= .85 else GROUPS[2]
    return GROUPS[1] if score <= .08 else GROUPS[3]


def read():
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf8"))


def predict_pool(engine, model, rows, version, fingerprint, progress, is_current):
    # 按长度组批减少补齐开销，最终恢复原始文件顺序。
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    output = [None] * len(rows)
    for start in range(0, len(order), 8):
        batch = order[start:start+8]
        predictions = engine.predict([rows[i]["text"] for i in batch], model)
        for i, prediction in zip(batch, predictions, strict=True):
            output[i] = prediction
        progress(start + len(batch), len(rows))
    if not is_current():
        raise ValueError("预测期间模型或原始池已更新，请重新预测。")
    data = dict(version=version, fingerprint=fingerprint, predictions=output,
                time=datetime.now().isoformat(timespec="seconds"))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_name(uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        tmp.replace(CACHE)
    finally:
        tmp.unlink(missing_ok=True)
    return data

