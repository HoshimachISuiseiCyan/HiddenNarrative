"""未标注池分组与整批转入。分组以函数 2.3 最高片段分为准。"""
from collections import Counter

import streamlit as st

import pool_scores as scores
import pool_weak
import review_store as store
from review_data import cache_key, current_version, engine


def group_filter(rows, split):
    counts = Counter(r.get("pool_group", "导入弱标") for r in rows)
    choices = ["全部", *scores.GROUPS]
    if counts["导入弱标"]:
        choices.append("导入弱标")
    chosen = st.segmented_control(
        "按预测分组", choices, default="全部", required=True, key="groups_" + split,
        format_func=lambda name: f"{name}  {len(rows) if name == '全部' else counts[name]:,}",
        label_visibility="collapsed")
    st.caption("按实际模型票分正负。正票且分数 ≥ 0.85 为高正，负票且分数 ≤ 0.08 为高负，其余为中正或中负。弃权归入待复核。没有候选的帖子单列。分数未经校准。")
    if chosen != "全部":
        rows = [r for r in rows if r.get("pool_group", "导入弱标") == chosen]
    return rows, chosen


def show_pool(rows, version, model):
    token, imported = pool_weak.snapshot()
    fp = cache_key("unlabeled", model)
    batch = scores.read()
    ready = (batch and batch["version"] == version and batch["fingerprint"] == fp
             and len(batch["predictions"]) == len(rows))
    def current():
        return version == current_version() and fp == cache_key("unlabeled", model)

    def send(selected):
        if not current():
            raise ValueError("模型或未标注池已更新，请刷新再操作。")
        count = pool_weak.transfer(selected, version, batch["time"], store.read_all(), token)
        st.session_state.notice = (f"已写入或更新 {count:,} 条弱标签，跳过 {len(selected)-count:,} 条已复核或重复正文。"
                                   "可在「弱标签」查看，重训后生效。")
        st.rerun()

    actions = st.columns([1, 1.15, 1.6, 1])
    all_clicked = actions[0].button("全部转入弱标签", key="pool_all", type="primary",
                                    width="stretch", disabled=not ready,
                                    help="使用当前全池分组结果，忽略筛选，覆盖同一原文的旧自动判断。")
    subset = actions[1].empty()
    rerun_all = actions[2].button("用当前模型重新预测并全部转入", key="pool_predict_all",
                                    width="stretch", help="重新计算全池分数，完成后直接转入弱标签。")
    refresh = actions[3].button("仅重新预测分组", width="stretch", key="pool_refresh")
    if refresh or rerun_all:
        bar = st.progress(0, text="正在载入当前模型…")
        def progress(i, n):
            bar.progress(i / n, text=f"全池预测中　{i:,} / {n:,}　·　完成前请停留在此页")
        batch = scores.predict_pool(engine(), model, rows, version, fp, progress, current)
        ready = True
        bar.empty()
        if refresh:
            st.session_state.notice = "全池预测和各组统计已更新，未更改弱标签。"
            st.rerun()
    if not ready:
        st.info("当前模型或数据没有匹配的分组结果。点「仅重新预测分组」查看各组，或直接重新预测并全部转入。")
        return rows, "未分组", None
    used = 0
    for row, pred in zip(rows, batch["predictions"], strict=True):
        key = store.identity(row["text"])
        row.update(prediction=pred, pool_group=scores.group(pred["score"],pred["vote"]), pool_score=pred["score"],
                   pool_version=version, pool_time=batch["time"])
        if key in imported:
            row["转入状态"] = "本版已转入" if imported[key]["version"] == version else "旧版已转入"
            used += 1
        else:
            row["转入状态"] = "未批量转入"
    if all_clicked or rerun_all:
        send(rows)
    st.caption(f"全池 {len(rows):,} 条　·　已批量转入 {used:,} 条　·　模型 {version[:8]}　·　"
               f"预测于 {batch['time'].replace('T',' ')}。转入保留原帖，同一正文更新自动判断，跳过人工复核。"
               "弃权仅供复核，重训时跳过。")
    selected, chosen = group_filter(rows, "unlabeled")
    def transfer_filtered(filtered):
        if subset.button(f"转入筛选结果（{len(filtered):,}）", key="pool_subset",
                         width="stretch", disabled=not filtered or len(filtered)==len(rows),
                         help="包含当前筛选的所有页。"):
            send(filtered)
    return selected, chosen, transfer_filtered

