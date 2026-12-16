"""五个独立提示词的本机推理检查界面。"""

import pandas as pd
import streamlit as st

from src.labeling.fusion.majority import aggregate_majority_vote
from src.labeling.learned_functions import FUNCTIONS
from src.labeling.local_llm import local_functions


def show_local_inspector(config):
    st.caption("Qwen2.5-3B-Instruct · 本地提示词推理 · 1 支持风险，0 支持非风险，-1 弃权")
    with st.form("local_vote_form"):
        chosen = st.selectbox("选择本地大模型任务", ["all", *FUNCTIONS],
                              format_func=lambda key: "全部五个函数" if key == "all" else FUNCTIONS[key].title)
        text = st.text_area("本地大模型待检查正文")
        submitted = st.form_submit_button("运行本地大模型")
    if not submitted:
        return
    if not text.strip():
        st.warning("请输入帖子正文。")
        return
    try:
        with st.spinner("正在本机加载模型并投票…"), local_functions(config) as functions:
            names = list(FUNCTIONS) if chosen == "all" else [chosen]
            votes = {name: functions[name](text) for name in names}
    except (OSError, ValueError, RuntimeError) as error:
        st.error(str(error))
        return
    st.dataframe(pd.DataFrame([{"函数": FUNCTIONS[name].title, "投票": vote}
                               for name, vote in votes.items()]), hide_index=True)
    if chosen == "all":
        result = aggregate_majority_vote(pd.Series(votes), config["labeling"]["min_votes"])
        st.metric("本地大模型投票融合", str(result))
