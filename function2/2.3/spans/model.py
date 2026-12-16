"""2.3 的位置单位是原文 Unicode 码点。每个候选必须是一个完整表情。"""
import json
from functools import lru_cache
from pathlib import Path
from unicodedata import category, normalize

import emoji
import regex

DATA = Path(__file__).resolve().parents[1] / "data"
LOW, HIGH = .25, .75
CLUSTER = regex.compile(r"\X")


@lru_cache(maxsize=4096)
def symbol(raw):
    # 兼容某些输入法在默认彩色字符后多发的 VS16。保留完整原文坐标。
    if raw in emoji.EMOJI_DATA:
        return raw
    if raw.endswith("\ufe0f") and raw[:-1] in emoji.EMOJI_DATA:
        return raw[:-1]
    return ""


def name_of(raw):
    code = symbol(raw)
    if not code:
        return ""
    return emoji.demojize(code, language="zh", delimiters=("", "")).replace("_", " ")


def candidates(text):
    for match in CLUSTER.finditer(text):
        code = symbol(match.group())
        if code and emoji.EMOJI_DATA[code]["status"] != emoji.STATUS["component"]:
            yield match.span()


def valid_span(text, a, b):
    return (type(a) is int and type(b) is int and 0 <= a < b <= len(text)
            and (a, b) in candidates(text))


def text_key(text):
    # 保留数字键帽前的 # 和 *，防止两种表情退化为相同的符号。
    normalized = normalize("NFKC", text).casefold().replace("\ufe0f", "")
    return "".join(c for i, c in enumerate(normalized) if not c.isspace() and
                   (not category(c).startswith("P") or normalized[i+1:i+2] == "\u20e3"))


def read_posts(directory, require_labels=False):
    rows = []
    for file in sorted(directory.glob("*.jsonl")):
        with file.open(encoding="utf-8-sig") as source:
            for i, line in enumerate(source, 1):
                if not line.strip():
                    continue
                where = f"{file.name} 第 {i} 行"
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{where} JSON 格式错误。") from exc
                if not isinstance(r, dict) or not isinstance(r.get("text"), str) or not text_key(r["text"]):
                    raise ValueError(f"{where} 缺少有效正文。")
                t, spans = r["text"], r.setdefault("spans", None)
                r.setdefault("source", file.name)
                r.setdefault("id", f"{file.stem}-{i}")
                if not isinstance(r["source"], str) or not isinstance(r.get("original", ""), str):
                    raise ValueError(f"{where} 来源与原写必须是字符串。")
                if not isinstance(r.get("family"), (type(None), str, int)):
                    raise ValueError(f"{where} 家族编号应为字符串或整数。")
                if require_labels and spans is None:
                    raise ValueError(f"{where} 缺参考位置。负例请填写空数组。")
                if spans is not None:
                    allowed = set(candidates(t))
                    if (not isinstance(spans, list) or
                        any(not isinstance(v, list) or len(v) != 2 or any(type(n) is not int for n in v)
                            or tuple(v) not in allowed for v in spans) or
                        any(p[1] > q[0] for p, q in zip(spans, spans[1:]))):
                        raise ValueError(f"{where} 请按顺序逐个圈完整表情，不含邻字，不可重叠。")
                    if "label" in r and r["label"] != int(bool(spans)):
                        raise ValueError(f"{where} 标签与表情位置不一致。")
                rows.append(r)
    return rows


def identity_keys(row):
    yield "text:" + text_key(row["text"])
    if row.get("family") not in (None, ""):
        yield "family:" + str(row["family"])
    if row.get("original"):
        yield "text:" + text_key(row["original"])


def check_sets(train, pool, weak, dev, test):
    seen = {}
    for split, rows in (("训练",train+pool),("验证",dev),("测试",test)):
        local = set()
        for row in rows:
            key = text_key(row["text"])
            if key in local:
                raise ValueError(f"重复正文 {row['id']}")
            local.add(key)
            for k in identity_keys(row):
                if k and seen.setdefault(k,split)!=split:
                    raise ValueError(f"{row['id']} 与其他集合存在同文或同源冲突")
    for row in weak:
        if any(seen.get(key, "训练") != "训练" for key in identity_keys(row)):
            raise ValueError(f"{row['id']} 的配对原写或家族与验证或测试集冲突")
    membership = {r["text"]:r for r in pool}
    if len({text_key(r["text"]) for r in weak})!=len(weak):
        raise ValueError("配对弱标签重复")
    for r in weak:
        src = membership.get(r["text"])
        if not src or src.get("family")!=r.get("family") or src["id"]!=r["id"]:
            raise ValueError(f"{r['id']} 与未标注池不匹配，请核对配对标签")


def evaluate(rows,predictions,bundle):
    seen = set(bundle["used_keys"])
    hits = proposed = expected = novel = correct_novel = covered = correct = n = 0
    for row,p in zip(rows,predictions,strict=True):
        k=text_key(row["text"])
        if k in seen or row["spans"] is None:
            continue
        seen.add(k)
        n+=1
        gold, pred = set(map(tuple,row["spans"])),set(map(tuple,p["spans"]))
        new = {(a,b) for a,b in gold if row["text"][a:b] not in bundle["seen_terms"]}
        hits+=len(gold & pred)
        proposed+=len(pred)
        expected+=len(gold)
        novel+=len(new)
        correct_novel+=len(pred & new)
        if p["vote"]!=-1:
            covered+=1
            correct+=int(p["vote"]==bool(gold))
    return dict(n=n,hits=hits,proposed=proposed,expected=expected,unseen_hits=correct_novel,
                unseen_total=novel,covered=covered,correct=correct)
