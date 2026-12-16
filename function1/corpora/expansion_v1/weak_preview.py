"""按当前种子重选待复核样本，不覆盖已训练的片段分类头或人工记录。"""
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from spans.model import prepare_training, DATA

def build():
    inputs = [p for split in ("train", "unlabeled") for p in (DATA / split).glob("*.jsonl")]
    digest = sha256()
    for path in sorted(inputs):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    seeds, positive, negative, _ = prepare_training(DATA)
    payload = dict(input_sha256=digest.hexdigest(),
                   teacher_sha256=sha256((ROOT/"spans/model.py").read_bytes()).hexdigest(),
                   seeds=len(seeds), positives=len(positive), negatives=len(negative),
                   rows=positive+negative)
    tmp = HERE / (uuid4().hex+".tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf8")
    tmp.replace(HERE/"weak_preview.json")
    print(len(seeds),len(positive),len(negative))

if __name__ == "__main__":
    build()
