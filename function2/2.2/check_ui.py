"""将原文坐标、读音依据和作者用法分开展示。"""
import streamlit as st
from marking import display
from review_data import predictions, load_model

EXAMPLES = {"谐音攻击":"你这个沸物，连这点事都做不好。",
            "字面用法":"蝴蝶在花间飞舞。",
            "近音替换":"你个脑馋，连这点事都做不好。",
            "劝阻引用":"不要叫别人沸物。",
            "同词两处":"别叫他沸物，你才是沸物。",
            "多段攻击":"你们两个，一个煞笔，一个沸物。"}


def check(version):
    head = load_model(version).get("head") or {}
    joint = head.get("policy") == "context-v2"
    mode = "已训练片段分类器 · 歧义时复核" if joint else ("已启用训练候选" if head else "底座直接推理")
    st.caption(f"Qwen3.5-4B · Q5_K_M　/　{mode}　/　仅在本机处理，检查内容不加入训练集")
    st.write("输入一条帖子，检查作者是否借汉字谐音或近音攻击他人。")
    for col,(name,example) in zip(st.columns(len(EXAMPLES)),EXAMPLES.items()):
        if col.button(name,width="stretch"):
            st.session_state.post = example
    text = st.text_area("帖子原文",key="post",height=125,placeholder="粘贴完整正文，或从上方选择示例")
    control, note = st.columns([1,3],vertical_alignment="center")
    if control.button("检查帖子",type="primary",width="stretch"):
        if not text.strip():
            st.info("请先输入正文。")
            return
        st.session_state.checked = (version,text)
    note.caption("首次语境复核会加载本地大模型。仅有直接侮辱、拼音或缩写时，本项不投正票。")
    if st.session_state.get("checked") != (version,text):
        return
    with st.spinner("正在核对候选读音与作者用法…"):
        p = predictions(version,(text,))[0]
    message = {1:"检出谐音攻击",0:"未检出谐音攻击",-1:"弃权，建议人工复核"}[p["vote"]]
    with st.container(border=True):
        st.subheader(f"{message}　·　单项票 {p['vote']}")
        display(text,boxes=p["spans"])
        st.caption(f"命中 {len(p['spans'])} 处　·　建议融合票 {p['fusion_vote']}　·　坐标从 0 开始，右端不含")
    if p["details"]:
        fields = ("原词","还原","位置","读音关系","作者用法","片段分","判断")
        if joint:
            fields = ("原词","还原","位置","读音关系","训练分","复核","片段分","判断")
        table = [{k:row.get(k) for k in fields} for row in p["details"]]
        st.dataframe(table,hide_index=True,width="stretch",
                     column_config={"片段分":st.column_config.NumberColumn(format="%.3f")})
        for row in p["details"]:
            st.caption(f"{row['位置']}　{row['变化字读音']}　·　{row['核对']}")
        if joint:
            st.caption(f"训练分来自语境分类器。歧义时结合原文用法复核，片段分达到 {head['selected']['cut']:.2f} 可命中。"
                       "分数未经概率校准。低分、明确转述和孤立词可直接分流。")
        else:
            st.caption("片段分来自底座对攻击用法的词元分数，未经校准。")
    else:
        st.info("没有找到可报告的谐音候选。此结果只针对本项，不代表整帖无攻击。")
    if p["rejected"]:
        with st.expander("查看读音或长度不符的候选"):
            st.dataframe(p["rejected"],hide_index=True,width="stretch")
