"""可单独启动的函数一检查页面。"""

from pathlib import Path
import sys

import joblib
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spans.render import highlighted
from spans.model import DATA, MODEL, evaluate, inspect_post, read_posts, train


@st.cache_resource(max_entries=2)
def current_model(stamp: tuple):
    return joblib.load(MODEL)


@st.cache_data(max_entries=6)
def inspected_split(split: str, files: tuple, model_stamp: tuple):
    """文件或模型更新后自动重新计算，翻页与搜索使用同一次预测。"""
    rows = read_posts(DATA / split)
    bundle = current_model(model_stamp)
    predictions = [inspect_post(bundle["model"], row["text"]) for row in rows]
    return rows, predictions


def show_prediction(text: str, result: dict) -> None:
    score = result["score"]
    display_score = "—" if score is None else f"{score:.3f}"
    st.caption(f"模型圈选（黄色） · 投票 {result['vote']} · 分数 {display_score}")
    st.markdown(highlighted(text, result["spans"]), unsafe_allow_html=True)
    if not result["spans"]:
        st.caption("未圈出片段")


def show_evaluation(rows, predictions, bundle) -> None:
    stats = evaluate(rows, predictions, bundle)
    st.write(f"可用于独立评价的标注帖 {stats['n']} 条")
    if not stats["n"]:
        return
    hits, pred, gold = stats["hits"], stats["proposed"], stats["expected"]
    metrics = st.columns(3)
    metrics[0].metric("片段精确率", f"{hits / pred:.1%}" if pred else "—")
    metrics[1].metric("片段召回率", f"{hits / gold:.1%}" if gold else "—")
    metrics[2].metric("片段 F1", f"{2*hits / (pred+gold):.3f}" if pred+gold else "—")
    st.caption(f"按原文边界完全一致计分。参考片段 {gold} 个，模型圈选 {pred} 个，命中 {hits} 个。"
               f"未见表达按完整字串统计，命中 {stats['unseen_hits']} / {stats['unseen_total']} 处。"
               f"给出确定判断的帖子 {stats['covered']} 条，其中 {stats['correct']} 条与参考一致。")


def main() -> None:
    st.set_page_config(page_title="函数一 · 直接侮辱", layout="wide")
    st.title("直接侮辱片段检查")
    st.caption("1 检测到直接侮辱 · 0 未检测到直接侮辱 · -1 证据不足")
    with st.sidebar:
        st.header("函数一训练")
        for label, name in (("片段标注训练集", "train"), ("未标注训练帖", "unlabeled"), ("独立测试集", "test")):
            st.caption(label)
            st.code(str(DATA / name), language=None)
        if st.button("训练函数一", type="primary"):
            try:
                with st.spinner("正在学习片段并生成弱标签…"):
                    train()
                st.success("训练完成")
            except (ValueError, OSError) as error:
                st.error(str(error))
    if not MODEL.is_file():
        st.info("准备训练集后，点击左侧「训练函数一」。")
        return
    stat = MODEL.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)
    bundle = current_model(stamp)
    st.sidebar.caption(f"种子帖 {bundle['seed_count']} 条 · 本轮采用自动正例 {bundle['pseudo_positive']} 条、"
                       f"自动负例 {bundle['pseudo_negative']} 条。")

    inspect_tab, live_tab = st.tabs(["逐帖检查", "输入新帖"])
    with inspect_tab:
        splits = {"test": "测试集", "train": "训练集", "unlabeled": "未标注训练帖"}
        split = st.selectbox("数据集", list(splits), format_func=splits.get)
        paths = sorted((DATA / split).glob("*.jsonl"))
        files = tuple((path.name, path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
        try:
            rows, predictions = inspected_split(split, files, stamp)
        except (ValueError, OSError) as error:
            st.error(str(error))
            rows, predictions = [], []
        if split == "test":
            show_evaluation(rows, predictions, bundle)
        left, right = st.columns(2)
        query = left.text_input("搜索原文或帖子编号")
        vote = right.selectbox("筛选投票", ["全部", "1", "0", "-1"])
        reference = st.checkbox("显示参考标注（蓝色）", value=split != "unlabeled")
        selected = [(r, p) for r, p in zip(rows, predictions, strict=True)
                    if (not query or query in r["text"] or query in r["id"])
                    and (vote == "全部" or str(p["vote"]) == vote)]
        page_size = 10
        pages = max(1, (len(selected) + page_size - 1) // page_size)
        st.caption(f"共 {len(selected)} 条 · 每页 {page_size} 条")
        page = st.number_input("页码", min_value=1, max_value=pages, value=1, step=1) if pages > 1 else 1
        for row, result in selected[(page-1)*page_size:page*page_size]:
            with st.container(border=True):
                st.text(f"{row['id']}  ·  {row['source']}")
                show_prediction(row["text"], result)
                if reference and row["spans"] is not None:
                    st.caption("参考标注（蓝色）" if row["spans"] else "参考标注 · 无直接侮辱片段")
                    if row["spans"]:
                        st.markdown(highlighted(row["text"], row["spans"], True), unsafe_allow_html=True)
    with live_tab:
        with st.form("direct_insult_input"):
            text = st.text_area("帖子原文", placeholder="你这个笨蛋，怎么又来了？")
            if st.form_submit_button("圈选直接侮辱片段"):
                if text.strip():
                    show_prediction(text, inspect_post(bundle["model"], text))
                else:
                    st.info("请输入帖子原文。")


if __name__ == "__main__":
    main()
