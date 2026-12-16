"""单帖检查。始终在用户原文上定位，展示每一处的判断。"""
import streamlit as st
from marking import display
from review_data import load_model, predictions
from spans.model import candidates

EXAMPLES = {
    "表情替换": "你这个🐶东西，滚开！",
    "字面用法": "今天带🐶出门散步。",
    "情绪表情": "你是个废物😂",
    "劝阻引用": "不要骂他是🐶东西。",
    "同图两处": "别叫他🐶东西，你才是🐶东西！",
    "直骂与表情": "你这个白痴，我还得回家遛🐶",
}


def check(version):
    head = load_model(version).get("head")
    mode = "底座与已训练片段分类器" if head else "底座直接推理"
    st.caption(f"Qwen3.5-4B · Q5_K_M　/　{mode}　/　本机处理，检查内容不加入训练集")
    st.write("输入一条帖子，检查作者是否用表情替代了攻击他人的字词。")
    for col, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state.post = example
    text = st.text_area("帖子原文", key="post", height=125, placeholder="粘贴完整正文，或从上方选择示例")
    count = sum(1 for _ in candidates(text))
    control, note = st.columns([1, 3], vertical_alignment="center")
    if control.button("检查帖子", type="primary", width="stretch"):
        if not text.strip():
            st.info("请先输入正文。")
            return
        st.session_state.checked = (version, text)
    note.caption(f"识别到 {count} 个 Unicode 表情，逐个检查。首次检查表情需加载本地模型。")
    if st.session_state.get("checked") != (version, text):
        st.caption("支持肤色、国旗和组合表情。图片、贴纸和平台自定义代码暂不识别。")
        return
    with st.spinner(f"正在检查 {count} 个表情的语境与作者用法…"):
        result = predictions(version, (text,))[0]
    message = {1:"检出表情替换攻击", 0:"未检出表情替换攻击", -1:"弃权，建议人工复核"}[result["vote"]]
    with st.container(border=True):
        st.subheader(f"{message}　·　单项票 {result['vote']}")
        display(text, boxes=result["spans"])
        pending = sum(r["判断"] == "待复核" for r in result["details"])
        st.caption(f"命中 {len(result['spans'])} 处　·　待复核 {pending} 处　·　建议融合票 {result['fusion_vote']}　·　坐标从 0 开始，右端不含")
    if not result["details"]:
        st.info("正文没有可检查的 Unicode 表情，本项不判断直接侮辱、缩写或汉字谐音。")
        return
    fields = ["原词", "图标名称", "位置", "还原", "作者用法"]
    if head:
        fields.extend(["底座分", "训练分"])
    fields.extend(["片段分", "判断", "核对"])
    table = [{k: row[k] for k in fields} for row in result["details"]]
    conf = {k: st.column_config.NumberColumn(format="%.3f") for k in fields if k.endswith("分")}
    conf["原词"] = st.column_config.TextColumn("表情")
    st.dataframe(table, hide_index=True, width="stretch", column_config=conf)
    if head:
        pick = head["selected"]
        st.caption(f"作者用法由底座判断。底座分占 {pick['alpha']:.0%}，其余来自本地分类器。"
                   f"片段分达到 {pick['cut']:.2f} 时命中。")
    else:
        st.caption("底座按原文判断，再复核可能的攻击用法。两次都支持攻击且复核分达到 0.75 时命中。")
    st.caption("还原仅供核对，分数未经概率校准。未命中只代表本项未检出，整帖仍可能有其他攻击。")
