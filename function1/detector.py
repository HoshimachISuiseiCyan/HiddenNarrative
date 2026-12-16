"""函数一：冻结本地 COLD 编码器，用带位置的样本学习直接侮辱片段。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import BertForSequenceClassification, BertTokenizerFast

from download_model import MODEL_DIR, REVISION
from spans.model import (DATA, CHAR_THRESHOLD, HIGH, LOW, evaluate,
                         read_posts, spans_above, text_key)

ROOT = Path(__file__).resolve().parent
HEAD = ROOT / "models" / "direct_insult.joblib"
RESULTS = ROOT / "results"


class Detector:
    def __init__(self):
        """只加载 function1 中的权重。CUDA 可用时用显卡，否则用 CPU。"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR, local_files_only=True)
        self.encoder = BertForSequenceClassification.from_pretrained(
            MODEL_DIR, local_files_only=True, use_safetensors=True
        ).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, texts):
        """保留分词位置。长帖分成有重叠的窗口，一个位置只保留第一次出现的表示。"""
        for start in range(0, len(texts), 8):
            group = texts[start:start + 8]
            tokens = self.tokenizer(group, return_tensors="pt", padding=True, truncation=True,
                                    max_length=256, stride=48, return_offsets_mapping=True,
                                    return_overflowing_tokens=True)
            mapping = tokens.pop("overflow_to_sample_mapping").tolist()
            offsets = tokens.pop("offset_mapping").tolist()
            by_post = [{} for _ in group]
            offensive = [0.0] * len(group)
            for i in range(0, len(mapping), 8):
                inputs = {name: value[i:i+8].to(self.device) for name, value in tokens.items()}
                out = self.encoder(**inputs, output_hidden_states=True)
                # 中间层保留每个词的语境。原有输出头仍用于显示整帖冒犯分数。
                vectors = out.hidden_states[8].cpu().numpy()
                scores = out.logits.softmax(dim=-1)[:, 1].cpu().tolist()
                for j, score in enumerate(scores):
                    post = mapping[i+j]
                    offensive[post] = max(offensive[post], score)
                    for k, (a, b) in enumerate(offsets[i+j]):
                        if a != b and (a, b) not in by_post[post]:
                            by_post[post][(a, b)] = vectors[j, k].copy()
            yield from zip(by_post, offensive)

    def train(self, plan=None, progress=None, publish=True):
        """用标注片段和低权重伪片段训练新的分类头，保留原作者权重。"""
        import training_plan as plans
        if plan is None:
            plan = plans.build(joblib.load(HEAD) if HEAD.exists() else None)
        seeds, pseudo = plans.inputs(plan)
        rows = seeds + pseudo
        HEAD.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=HEAD.parent) as tmp:
            head = self.fit_head(rows, len(seeds), Path(tmp), progress)
        positive_count = sum(bool(r["spans"]) for r in pseudo)
        bundle = {"review_versions": plan["reviews"], "pseudo_rows": pseudo, "head": head, "revision": REVISION, "seed_count": len(seeds),
                  "pool_token": plan["token"], "pool_used": sum("pool_version" in r for r in pseudo),
                  "teacher_rows": plan["teacher"], "training_digest": plan["digest"],
                  "training_counts": plans.counts(plan["entries"]),
                  "pseudo_positive": positive_count, "pseudo_negative": len(pseudo)-positive_count,
                  "used_keys": {text_key(r["text"]) for r in rows},
                  "seen_terms": {r["text"][a:b] for r in rows for a, b in r["spans"]}}
        if not publish:
            return bundle
        with TemporaryDirectory(dir=HEAD.parent) as temp:
            staged = Path(temp) / HEAD.name
            joblib.dump(bundle, staged)
            staged.replace(HEAD)
        return bundle

    def fit_head(self, rows, seed_count, folder, progress=None):
        # 大池按批写出向量，避免同时持有所有词元、矩阵副本和 liblinear 稀疏展开。
        large = sum(len(r["text"]) for r in rows) > 80000
        features, labels, weights = [], [], []
        path = folder / "features.bin"
        order = list(range(len(rows)))
        if large:
            order.sort(key=lambda i: len(rows[i]["text"]))
        with path.open("wb") as stream:
            for done, (i, (tokens, _)) in enumerate(zip(order, self.encode([rows[i]["text"] for i in order]), strict=True), 1):
                if not tokens:
                    raise ValueError(f"帖子 {rows[i]['id']} 无有效词元，已停止训练。")
                if large:
                    stream.write(np.asarray(list(tokens.values()), dtype=np.float64).tobytes())
                else:
                    features.extend(tokens.values())
                for a, b in tokens:
                    labels.append(int(any(x <= a and b <= y for x, y in rows[i]["spans"])))
                    weights.append(1.0 if i < seed_count else 0.2)
                if progress and (done % 64 == 0 or done == len(rows)):
                    progress(8 + int(76 * done / len(rows)), f"提取文本特征　{done:,} / {len(rows):,} 条")
        if len(set(labels)) < 2:
            raise ValueError("训练集需要同时包含标注过的侮辱片段和普通文字。")
        if progress:
            progress(86, f"拟合分类头　{len(rows):,} 条帖子 · {len(labels):,} 个词元")
        head = LogisticRegression(C=0.2, solver="lbfgs" if large else "liblinear",
                                  random_state=42, max_iter=300)
        if large:
            matrix = np.memmap(path, mode="r", dtype=np.float64)
            try:
                head.fit(matrix.reshape(len(labels), -1), labels, sample_weight=weights)
            finally:
                del matrix
        else:
            head.fit(np.stack(features), labels, sample_weight=weights)
        return head

    def predict(self, texts, bundle):
        """用最高片段分数投 1、0 或 -1，并返回可在原文直接切片的位置。"""
        if bundle["revision"] != REVISION:
            raise ValueError("编码器版本与片段分类头不匹配，请重新训练函数一。")
        results = []
        for text, (tokens, offensive) in zip(texts, self.encode(texts)):
            if not tokens:
                results.append({"vote": -1, "score": None, "spans": [], "offensive": offensive})
                continue
            probabilities = bundle["head"].predict_proba(np.stack(list(tokens.values())))[:, 1]
            chars = np.zeros(len(text))
            for (a, b), p in zip(tokens, probabilities):
                chars[a:b] = np.maximum(chars[a:b], p)
            score = float(chars.max())
            results.append({"score": score, "spans": spans_above(chars, CHAR_THRESHOLD),
                            "vote": 1 if score >= HIGH else 0 if score <= LOW else -1,
                            "offensive": offensive})
        return results


def test_results(detector, bundle):
    """按独立且有标注的正文评价。标注里的空列表表示已确认没有片段。"""
    rows = read_posts(DATA / "test")
    predictions = detector.predict([row["text"] for row in rows], bundle)
    stats = evaluate(rows, predictions, bundle)
    seen = set(bundle["used_keys"])
    records = []
    for row, result in zip(rows, predictions):
        key = text_key(row["text"])
        counted = row["spans"] is not None and key not in seen
        if row["spans"] is not None:
            seen.add(key)
        gold = None if row["spans"] is None else int(bool(row["spans"]))
        vote = result["vote"]
        outcome = ("未计分" if not counted else "弃权" if vote == -1 else
                   "正确" if vote == gold else "误报" if vote == 1 else "漏报")
        records.append({"编号": row["id"], "原文": row["text"], "投票": vote, "参考标签": gold,
                        "判断": outcome, "模型圈选": " | ".join(row["text"][a:b] for a,b in result["spans"]),
                        "参考片段": " | ".join(row["text"][a:b] for a,b in row["spans"] or []),
                        "来源": row["source"]})
    return stats, pd.DataFrame(records, columns=["编号","原文","投票","参考标签","判断","模型圈选","参考片段","来源"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="独立训练或测试函数一")
    parser.add_argument("action", choices=["train", "test"])
    args = parser.parse_args()
    detector = Detector()
    if args.action == "train":
        fitted = detector.train()
        print("已训练，种子帖", fitted["seed_count"], "伪正例", fitted["pseudo_positive"],
              "伪负例", fitted["pseudo_negative"])
    else:
        stats, df = test_results(detector, joblib.load(HEAD))
        RESULTS.mkdir(exist_ok=True)
        df.to_csv(RESULTS / "test_predictions.csv", index=False, encoding="utf-8-sig")
        print(stats)
