"""函数 2.1的逐帖标注、分页和单条预测。"""
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from review_data import (EXAMPLES, TITLE, cache_key, current_version, dataset,
                         predictions)
import review_store as store
import pool_ui
import pool_weak
from marking import display

PAGES = {"帖子列表": "posts", "检查帖子": "check", "训练与结果": "summary"}
SPLITS = {"弱标签": "weak", "未标注池": "unlabeled", "人工修正": "fixed",
          "人工与参考标签": "train", "验证集": "dev", "测试集": "test"}
EDITABLE = {"weak", "unlabeled", "fixed"}
ROOT = Path(__file__).resolve().parent
post_list = st.components.v2.component(
    "initial_attack_posts",
    html='<section class="fn21-posts" aria-label="帖子与标注"></section>',
    css=(ROOT / "posts.css").read_text(encoding="utf8"),
    js=(ROOT / "posts.js").read_text(encoding="utf8"),
    # 让浏览器的文字选择范围与帖子正文属于同一 DOM。
    isolate_styles=False,
)


def check(version):
    for col, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state.post = example
    text = st.text_area("帖子原文", key="post", height=125, placeholder="粘贴一条完整的中文帖子")
    if st.button("检查帖子", type="primary"):
        if not text.strip():
            st.info("请先输入正文。")
            return
        st.session_state.checked = (version, text)
    if st.session_state.get("checked") == (version, text):
        p = predictions(version, (text,))[0]
        label = {-1: "弃权", 0: "未检出", 1: TITLE}[p["vote"]]
        st.write(f"**模型判断　{label}**　·　投票 {p['vote']}")
        if p["score"] is not None:
            st.caption(f"最高片段分 {p['score']:.3f}　·　单项 0 在融合时转为弃权")
        display(text, boxes=p["spans"])
        if p["details"]:
            panel = [{k:r[k] for k in ("缩写","位置","判断","片段分")} for r in p["details"]]
            for record, detail in zip(panel,p["details"],strict=True):
                record["攻击原写参考"] = detail["配对参考"] if detail["判断"]=="命中" else "—"
            st.dataframe(panel, hide_index=True, width="stretch")
            st.caption("位置从 0 开始，右端不含。命中时显示相同首字母在本轮配对训练中出现过的攻击原写，仅供核对。")
            with st.expander("查看 CNMBERT 原始还原候选"):
                st.caption("仅按拼音首字母和语境生成，可能不成词，也可能与实际含义无关。文字猜测不参与投票。")
                st.dataframe([{k:r[k] for k in ("缩写","位置","底座候选")} for r in p["details"]],hide_index=True,width="stretch")
        else:
            st.info("没有找到 2～10 个字母组成的缩写候选。全拼、单个字母和其他改写另行判断。")


def filter_rows(rows, split, records):
    reviewable = split in ("weak", "unlabeled")
    cols = st.columns([2.6, 1.25, 1.25, 1] if split in ("weak", "test") else [3, 1.5, 1])
    query = cols[0].text_input("搜索原文或编号", placeholder="输入关键词或帖子编号",
                               key="search"+split).strip().casefold()
    size = cols[-1].selectbox("每页条数", [20, 50, 100, 200], index=1, key="page_size")
    label = status = result = source = "全部"
    if split != "unlabeled":
        labels = ["全部", "正例 1", "反例 0"]
        if split == "weak":
            labels.append("弃权 -1")
        label = cols[1].selectbox("标签", labels, key="label"+split)
    if reviewable:
        status = cols[-2].selectbox("复核状态", ["全部", "待复核", "已复核"], key="status"+split)
    if split == "test":
        result = cols[2].selectbox("判断", ["全部", "误报", "漏报", "命中", "正确未命中", "未计分", "弃权"])
    if query:
        rows = [r for r in rows if query in r["text"].casefold() or query in str(r["id"]).casefold()]
    if label != "全部":
        rows = [r for r in rows if r.get("label") == int(label.split()[-1])]
    if status != "全部":
        rows = [r for r in rows if (store.identity(r["text"]) in records) == (status == "已复核")]
    if result == "弃权":
        rows = [r for r in rows if r["prediction"]["vote"] == -1]
    elif result != "全部":
        rows = [r for r in rows if r["result"] == result]
    with st.expander("来源筛选与数据导出", on_change="rerun") as panel:
        sources = sorted({r["source"] for r in rows})
        if len(sources) > 1:
            source = st.selectbox("来源", ["全部"]+sources, key="source"+split)
        if source != "全部":
            rows = [r for r in rows if r["source"] == source]
        if panel.open and rows:
            frame = pd.json_normalize(rows).rename(columns={
                "id": "编号", "text": "原文", "label": "标签", "weak": "原弱标签",
                "source": "来源", "time": "修正时间", "spans": "参考区间",
                "pool_group": "预测分组", "pool_score": "分组分数", "pool_version": "预测模型",
                "pool_time": "预测时间", "prediction.score": "最高片段分",
                "confirmed": "原弱标签已确认", "weak_spans": "弱标区间", "prediction.vote": "模型票",
                "prediction.spans": "模型框", "result": "判断"})
            if "selection" in frame:
                frame["抽样索引"] = frame.pop("selection").map(
                    lambda x: f"{x[0]} / {x[1]}" if isinstance(x,list) else "")
            st.dataframe(frame, hide_index=True)
            st.download_button("导出筛选结果", frame.to_csv(index=False).encode("utf-8-sig"),
                               TITLE+"_"+split+".csv")
    return rows, size, (split, query, label, status, result, source, size)


def page_predictions(version, page):
    # 复核后列表可能只补进一条，避免为其余帖子重复跑编码器。
    if st.session_state.get("prediction_version") != version:
        st.session_state.prediction_version = version
        st.session_state.post_cache = {}
    cache = st.session_state.post_cache
    missing = tuple(dict.fromkeys(r["text"] for r in page
                                  if "prediction" not in r and r["text"] not in cache))
    if missing:
        with st.spinner("正在读取本页模型判断…"):
            cache.update(zip(missing, predictions(version, missing), strict=True))
    return [r["prediction"] if "prediction" in r else cache[r["text"]] for r in page]


def post_item(row, pred, fixed, split, model):
    text = row["text"]
    # 原文所带的参考、配对生成的弱标签、人工答案、实时预测分别传递。
    reference = row if split in ("train", "dev", "test") else {}
    manual = fixed or reference
    label = manual.get("label")
    spans = manual.get("spans") or []
    weak = row.get("weak") if split == "weak" else None
    prediction = pred or {}
    key = store.identity(text)
    info = [str(row["id"]), row["source"]]
    upstream = row.get("upstream", {})
    if "votes" in upstream:
        info.append("原网暴投票 " + "/".join(upstream["votes"]))
    elif "toxic_words" in upstream:
        info.append("原标注词 " + "、".join(upstream["toxic_words"]))
    elif "euphemism" in upstream:
        info.append("原有害委婉语标签 " + str(upstream["toxic"]))
    elif "toxic" in upstream:
        info.append("原有害标签 " + str(upstream["toxic"]))
    elif "offensive" in upstream:
        info.append("原冒犯标签 " + str(upstream["offensive"]))
    elif "role" in upstream:
        info.append("原角色 " + str(upstream["role"]))
    elif "label" in upstream:
        info.append("原欺凌标签 " + str(upstream["label"]))
    if row.get("pool_group"):
        score = row["pool_score"]
        info.append(row["pool_group"] + (f" · {score:.3f}" if score is not None else ""))
        if split == "weak":
            info.append("模型 " + row["pool_version"][:8])
        elif row.get("转入状态"):
            info.append(row["转入状态"])
    if row.get("reason") and split == "weak":
        info.append(row["reason"])
        if row.get("expansions"):
            info.append("原写参考　"+" · ".join(f"{k} → {v}" for k,v in row["expansions"].items()))
    if weak is not None:
        info.append("弃权 -1 · 需人工判断" if weak == -1 else f"弱标签 {weak}")
        if not fixed and weak != -1 and "弱标签训练状态" in row:
            info.append(row["弱标签训练状态"])
    elif split not in EDITABLE:
        info.append(f"参考 {label}" if label is not None else "无参考标签")
    if row.get("result"):
        info.append(row["result"])
    if fixed:
        applied = model.get("review_versions", {}).get(key) == fixed["revision"]
        info.append("已用于本轮" if applied else "待重训")
    return dict(key=key, text=text, info=info, label=label, spans=spans,
                revision=fixed["revision"] if fixed else None,
                confirmed=bool(fixed and fixed.get("confirmed")),
                time=fixed["time"].replace("T", " ") if fixed else None,
                weak_label=weak, weak=row.get("weak_spans", []) if split == "weak" else [],
                vote=prediction.get("vote"), boxes=prediction.get("spans", []),
                score=prediction.get("score"), )


def save_action(action, split, version, page, model):
    """仅接收当前可编辑页内帖子的判断与位置。原文、来源、自动建议由服务端提供。"""
    if split not in EDITABLE or action["kind"] not in ("save", "remove", "confirm"):
        raise ValueError("此集合只读。")
    if action.get("split") != split or action.get("version") != version or current_version() != version:
        raise ValueError("帖子来源或模型版本已更新，请刷新后再提交。")
    index = action["index"]
    if type(index) is not int or not 0 <= index < len(page):
        raise ValueError("帖子已不在本页，请刷新。")
    row = page[index]
    if store.identity(row["text"]) != action["key"]:
        raise ValueError("帖子顺序已变化，请刷新后重试。")
    expected = action["revision"]
    if action["kind"] == "confirm":
        if split != "weak" or expected is not None or row.get("weak") not in (0, 1):
            raise ValueError("只能确认尚未复核的弱标签。")
        if action.get("label") != row["weak"] or action.get("spans") != row["weak_spans"]:
            raise ValueError("原弱标签或位置已变化，请重新核对。")
        store.save(row, row["weak"], row["weak_spans"], number=1, confirmed=True)
        return "已确认原弱标签和片段，已加入人工修正训练集。"
    if action["kind"] == "remove":
        if not expected:
            raise ValueError("没有可撤回的修正。")
        store.save(row, 0, [], number=1, expected=expected, remove=True)
        return "已撤回人工修正，帖子回到待复核状态。"
    if split == "unlabeled" and not expected:
        weak_rows, _ = dataset(version, "weak", cache_key("weak", model))
        original = next((r for r in weak_rows if r["text"] == row["text"]), {})
        row = dict(row, weak=original.get("weak"), weak_spans=original.get("weak_spans", []))
    store.save(row, action["label"], action["spans"], number=1, expected=expected)
    return "已保存到人工修正训练集，重训后生效。"


def browse(version, model, records):
    source, comparison = st.columns([3, 1], vertical_alignment="center")
    name = source.segmented_control("帖子来源", list(SPLITS), default="弱标签", required=True,
                                label_visibility="collapsed")
    split = SPLITS[name]
    if split in ("train", "test", "dev"):
        st.caption("来源中的三票一致、人工帖标和人机协作指原语料的任务。2.1 单独判断缩写是否用于攻击。可展开「来源筛选与数据导出」区分原词对齐、负例迁移和助手标注。")
    show_model = comparison.toggle("对照模型预测", value=split == "test", key="compare_"+split,
                                   help="开启后显示蓝框、模型票和分数。预测不会填入人工标注。")
    if split == "fixed":
        rows = sorted(records.values(), key=lambda r: r["time"], reverse=True)
        for r in rows:
            applied = model.get("review_versions", {}).get(store.identity(r["text"]))
            r["训练状态"] = "已用于本轮" if applied == r["revision"] else "待重训"
    else:
        rows, _ = dataset(version, split, cache_key(split, model))
    if split == "weak":
        token = pool_weak.token()
        if "pseudo_rows" in model:
            adopted = {r["text"]: r for r in model["pseudo_rows"]}
            for row in rows:
                prior = adopted.get(row["text"])
                matches = (prior is not None and prior["spans"] == row["weak_spans"]
                           and prior.get("pool_version") == row.get("pool_version"))
                row["弱标签训练状态"] = ("弃权" if row["weak"] == -1 else
                                      "已用于当前模型" if matches else "当前模型未采用")
        if token:
            state = "批量变更待重训" if model.get("pool_token") != token else "已按此批重训"
            st.caption(f"{state}　·　当前模型实际使用弱标签 {model['pseudo_positive']+model['pseudo_negative']:,} 条。"
                       "弃权不自动训练，请手动选「有缩写攻击」并圈选片段，或选「无缩写攻击」。")
    if not rows:
        st.info("还没有人工修正。可在弱标签或未标注池的帖子右侧提交。" if split == "fixed" else "此集合暂无样本。")
        return
    total = len(rows)
    if split in ("dev","test"):
        positive = sum(bool(r.get("spans")) for r in rows)
        negative = sum(r.get("spans") == [] for r in rows)
        added = sum(str(r["id"]).startswith("v3-") for r in rows)
        st.caption(f"{name}共 {total:,} 条　·　正例 {positive:,} 条　·　负例 {negative:,} 条　·　第三批新增 {added:,} 条")
    group = None
    transfer_filtered = None
    if split == "unlabeled":
        rows, group, transfer_filtered = pool_ui.show_pool(rows, version, model)
    elif split == "weak" and token:
        rows, group = pool_ui.group_filter(rows, split)
    rows, size, filters = filter_rows(rows, split, records)
    if transfer_filtered:
        transfer_filtered(rows)
    filters += (group,)
    if st.session_state.get("post_filters") != (version, filters):
        st.session_state.post_filters = (version, filters)
        st.session_state.page_number = 1
    if not rows:
        st.info("当前筛选没有匹配的帖子，请调整筛选条件。")
        return
    pages = (len(rows)+size-1)//size
    number = min(pages, max(1, st.session_state.page_number))
    st.session_state.page_number = number
    start = (number-1)*size
    page = rows[start:start+size]
    preds = page_predictions(version, page) if show_model else [None] * len(page)
    editable = split in EDITABLE
    items = []
    for row, pred in zip(page, preds):
        fixed = records.get(store.identity(row["text"])) if editable else None
        items.append(post_item(row, pred, fixed, split, model))
    note = {
        "weak": "标签与双下划线都正确，点「完全正确并丢回」。需要修改时，先标注再点「丢回训练集」。",
        "unlabeled": "原帖没有标签。拖选原文标记缩写攻击，或点「无缩写攻击」后提交。",
        "fixed": "红字是已保存的人工片段。可拖选修改，或退回待复核。",
        "train": "红字是训练材料中的参考片段，原始数据只读。",
        "dev": "验证集只读，仅用于选择门槛。",
        "test": "红字是测试集参考片段。测试集只读，不加入训练。",
    }[split]
    if split == "weak" and "pseudo_rows" not in model and not token:
        note += " 当前为按现有种子生成的待复核候选，重训后生效。"
    if show_model:
        note += " 蓝框仅供对照。"
    st.caption(note + " 只圈用于攻击的首字母缩写本身。引用、劝阻、正常英文或全拼不圈。")
    result = post_list(key="post_list", data=dict(
        items=items, number=number, pages=pages, start=start, count=len(rows), total=total,
        editable=editable, version=version, split=split,
        saved=st.session_state.pop("saved_key", None)), on_action_change=lambda: None)
    action = result.action
    if action:
        if action["kind"] == "page":
            st.session_state.page_number = max(1, min(pages, int(action["number"])))
        else:
            try:
                message = save_action(action, split, version, page, model)
            except (ValueError, OSError, sqlite3.Error) as exc:
                st.session_state.post_error = str(exc)
            else:
                st.session_state.saved_key = action["key"]
                st.session_state.post_message = message
        st.rerun()
