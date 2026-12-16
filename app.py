"""面向毕业设计演示的轻量 Streamlit 可视化界面。"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import os

import pandas as pd
import streamlit as st

# 让界面可以直接复用已有的模型加载逻辑，不复制预测代码。
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.labeling.fusion.majority import aggregate_majority_vote
from src.labeling.learned_functions import FUNCTIONS, function_versions, load_function, load_functions, vote_posts
from src.models.vote_classifier import load_vote_classifier, output_directory, predict_votes
from src.ui.local_llm_page import show_local_inspector
from src.ui.weak_classifier_page import show_weak_classifier
from src.utils import load_config, resolve_project_path


st.set_page_config(page_title="社区隐性叙事识别", page_icon="🔍", layout="wide")


def read_json_if_exists(path: Path) -> dict[str, object] | None:
    """读取结果 JSON；不存在时返回 None，便于界面显示下一步操作提示。"""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def is_demo_data(path: Path) -> bool:
    """检查数据是否带有 demo_only 标记，防止示例指标被误作正式实验结论。"""
    if not path.is_file():
        return False
    try:
        sample = pd.read_csv(path, usecols=lambda column: column == "source", nrows=100)
    except (OSError, ValueError, pd.errors.ParserError):
        return False
    return "source" in sample.columns and not sample.empty and sample["source"].eq("demo_only").all()


def run_project_script(script_name: str, *args: str) -> tuple[bool, str]:
    """调用已有命令行脚本，保证网页与命令行使用完全一致的训练流程。"""
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script_name), *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
        check=False,
    )
    output = (result.stdout + "\n" + result.stderr).strip()
    return result.returncode == 0, output


def show_metrics(metrics: dict[str, object]) -> None:
    """以指标卡片和混淆矩阵表直观展示人工测试集的评价结果。"""
    st.subheader("人工测试集结果")
    columns = st.columns(4)
    for column, (label, key) in zip(
        columns,
        [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1")],
        strict=True,
    ):
        value = metrics.get(key)
        column.metric(label, "-" if value is None else f"{float(value):.4f}")

    matrix = metrics.get("confusion_matrix")
    if isinstance(matrix, list) and len(matrix) == 2:
        matrix_frame = pd.DataFrame(
            matrix,
            index=["真实：非风险(0)", "真实：风险(1)"],
            columns=["预测：非风险(0)", "预测：风险(1)"],
        )
        st.subheader("混淆矩阵")
        st.dataframe(matrix_frame, use_container_width=True)
        st.bar_chart(matrix_frame.T, use_container_width=True)


def label_to_text(value: object) -> str:
    """把内部标签值转换为界面中更容易理解的中文说明。"""
    if pd.isna(value) or value == -1:
        return "弃权"
    if value == 1:
        return "风险"
    if value == 0:
        return "非风险"
    return "未知"


def build_post_decision_table(config: dict, weak_path: Path, summary_path: Path) -> pd.DataFrame:
    """展示已保存的批量投票，票源一致时追加最终判断。"""
    posts = pd.read_csv(weak_path, encoding="utf-8-sig", dtype={"id": str})
    display = pd.DataFrame({
        "帖子编号": posts["id"], "帖子原文": posts["text"],
        **{spec.title: posts[name] for name, spec in FUNCTIONS.items()},
        "融合弱标签": posts["weak_label"],
    })
    try:
        bundle = load_vote_classifier(config)
    except FileNotFoundError:
        return display
    summary = read_json_if_exists(summary_path) or {}
    if summary.get("function_versions") == bundle["function_versions"]:
        display["最终分类器判断"] = predict_votes(bundle, posts)
    else:
        st.caption("批量投票与最终分类器使用的函数版本不同，重新生成弱标签可更新判断。")
    return display


def show_function_inspector(summary_path: Path, config: dict) -> None:
    """单独查看、训练和试用一个函数。"""
    engine = st.radio("标注引擎", ["已训练字符模型", "本地大模型"], horizontal=True)
    if engine == "本地大模型":
        show_local_inspector(config)
        return
    st.caption("1 支持风险 · 0 支持非风险 · -1 弃权")
    summary = read_json_if_exists(summary_path) or {}
    statistics = summary.get("functions", {})
    rows = []
    for name, spec in FUNCTIONS.items():
        counts = statistics.get(name, {})
        rows.append({
            "函数": spec.title, "模型": "已训练" if spec.checkpoint.is_file() else "待训练",
            "风险票": counts.get("risk_votes"), "非风险票": counts.get("safe_votes"),
            "弃权": summary["total_posts"] - counts["coverage_count"] if counts else None,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    name = st.selectbox("选择标注函数", list(FUNCTIONS), format_func=lambda key: FUNCTIONS[key].title)
    spec = FUNCTIONS[name]
    st.caption(spec.description)
    st.code(str(spec.directory / "data"), language=None)
    if st.button("训练所选函数", type="primary"):
        with st.spinner(f"正在训练{spec.title}…"):
            success, output = run_project_script("train_labeling_functions.py", "--function", name)
        (st.success if success else st.error)(output)

    try:
        function = load_function(name)
    except (OSError, ValueError) as error:
        st.info(str(error))
        return
    with st.expander("查看独立测试结果", expanded=True):
        report = function.report
        st.write(f"训练集 {report['train_n']} 条 · 测试集 {report['test_n']} 条 · 其中测试正例 {report['test_positive_n']} 条")
        columns = st.columns(3)
        for column, (label, key) in zip(
            columns, [("精确率", "precision"), ("召回率", "recall"), ("F1", "f1")], strict=True
        ):
            column.metric(label, f"{report[key]:.3f}")
        predictions = spec.directory / "test_predictions.csv"
        if predictions.is_file():
            st.download_button("下载逐帖测试结果", predictions.read_bytes(), file_name=f"{name}_test.csv", mime="text/csv")

    with st.form("inspect_labeling_function"):
        text = st.text_area("待检查的帖子正文")
        submitted = st.form_submit_button("检查所选函数")
    if submitted:
        if text.strip():
            vote = function(text)
            st.metric("投票", str(vote))
            st.caption(label_to_text(vote))
        else:
            st.warning("请输入待检查的正文。")


def show_live_fusion(config: dict) -> None:
    """用和批量脚本相同的模型与规则检查一条正文。"""
    st.subheader("新帖子投票与融合")
    with st.form("inspect_fusion"):
        text = st.text_area("帖子正文")
        submitted = st.form_submit_button("运行五个函数")
    if not submitted:
        return
    if not text.strip():
        st.warning("请输入帖子正文。")
        return
    try:
        functions = load_functions()
        voted = vote_posts(pd.DataFrame({"text": [text]}), functions)
        votes = voted.loc[0, list(FUNCTIONS)]
    except (OSError, ValueError) as error:
        st.error(str(error))
        return
    st.dataframe(pd.DataFrame({
        "函数": [spec.title for spec in FUNCTIONS.values()], "投票": votes.tolist(),
    }), hide_index=True, width="stretch")
    weak_label = aggregate_majority_vote(votes, config["labeling"]["min_votes"])
    st.metric("融合弱标签", str(weak_label))
    st.caption(label_to_text(weak_label))

    try:
        bundle = load_vote_classifier(config)
    except FileNotFoundError:
        st.info("在「最终分类器」训练后，可查看模型判断。")
        return
    if bundle["function_versions"] != function_versions(functions):
        st.info("标注函数已重训，请重新训练最终分类器。")
        return
    st.metric("最终分类器判断", str(int(predict_votes(bundle, voted)[0])))


def show_project_overview(config: dict, weak_path: Path, weak_summary_path: Path) -> None:
    """新帖预测与无标注帖子批量处理入口。"""
    st.caption("输入一条新帖即可查看五张票、融合弱标签和最终分类器判断。")
    show_live_fusion(config)

    st.divider()
    st.subheader("批量投票")
    raw_path = resolve_project_path(config["data"]["raw_posts_path"])
    if is_demo_data(raw_path):
        st.caption("当前待标注文件是 demo_only 示例。")
    if st.button("生成弱标签", disabled=not raw_path.is_file()):
        with st.spinner("正在执行弱监督标注…"):
            success, output = run_project_script("generate_weak_labels.py")
        (st.success if success else st.error)(output)

    if not weak_path.is_file():
        st.info("生成弱标签后，这里会显示无标注帖子的五张票。")
        return
    display = build_post_decision_table(config, weak_path, weak_summary_path)
    if st.checkbox("只显示有弱标签的帖子"):
        display = display[display["融合弱标签"] != -1]
    st.dataframe(display, hide_index=True, height=420)
    st.download_button(
        "下载逐帖判断结果 CSV", display.to_csv(index=False).encode("utf-8-sig"),
        file_name="post_decisions.csv", mime="text/csv",
    )


def show_final_classifier(config: dict) -> None:
    """训练最终分类器并展示实际入模的人工标注样本。"""
    st.subheader("最终分类器")
    st.caption("五张票是输入，人工标注是训练目标。人工标注中 1 表示风险，0 表示非风险。")
    training_source = st.radio("训练数据", ["COLD 人工标注", "自有人工标注 CSV"], horizontal=True)
    use_manual = training_source == "自有人工标注 CSV"
    if use_manual:
        st.caption(str(resolve_project_path(config["data"]["manual_labeled_path"])))
    if st.button("训练最终分类器", type="primary"):
        with st.spinner("正在给人工标注帖子投票，再训练最终分类器…"):
            args = ("--manual",) if use_manual else ()
            success, output = run_project_script("train.py", *args)
        (st.success if success else st.error)(output)

    try:
        bundle = load_vote_classifier(config)
    except FileNotFoundError as error:
        st.info(str(error))
        return
    dataset = bundle["dataset"]
    metrics = bundle["metrics"]
    st.caption(
        f"当前模型来源 {bundle['data_origin']} · 训练 {metrics['train_sample_count']:,} 条 · "
        f"测试 {metrics['test_sample_count']:,} 条 · 去重与排除后少 {bundle['skipped_count']:,} 条"
    )
    if dataset["source"].eq("demo_only").any():
        st.warning("当前最终分类器使用了 demo_only 示例样本，指标用于验证流程。")
    show_metrics(metrics)

    st.subheader("逐帖训练与测试数据")
    csv_path = output_directory(config) / bundle.get("posts_csv", "posts.csv")
    st.caption(f"本次完整 CSV · {csv_path}")
    st.caption("五个函数的票取 -1、0、1。表中的「人工标注」是数据集提供的整帖标签。")
    split_labels = {"train": "训练集", "test": "测试集", "all": "全部"}
    left, right = st.columns(2)
    split = left.selectbox("数据划分", list(split_labels), format_func=split_labels.get)
    filtered = dataset if split == "all" else dataset[dataset["split"].eq(split)]
    sources = sorted(filtered["source"].unique())
    index = right.selectbox("来源", range(len(sources) + 1),
                            format_func=lambda value: sources[value - 1] if value else "全部来源")
    if index:
        filtered = filtered[filtered["source"].eq(sources[index - 1])]
    query = st.text_input("搜索帖子原文或编号").strip()
    if query:
        found = filtered["text"].str.contains(query, case=False, regex=False)
        found |= filtered["id"].str.contains(query, case=False, regex=False)
        filtered = filtered[found]

    headings = {
        "id": "帖子编号", "text": "帖子原文", "label": "人工标注", "source": "来源",
        "split": "划分", "prediction": "测试集预测",
        **{name: spec.title for name, spec in FUNCTIONS.items()},
    }
    display = filtered.rename(columns=headings)
    st.caption(f"共 {len(display):,} 条")
    page_size = 200
    pages = max(1, (len(display) + page_size - 1) // page_size)
    page = st.number_input("页码", min_value=1, max_value=pages, step=1) if pages > 1 else 1
    start = (page - 1) * page_size
    current_page = display.iloc[start:start + page_size]
    selected = st.dataframe(
        current_page, hide_index=True, height=440, on_select="rerun", selection_mode="single-row",
        column_config={"帖子原文": st.column_config.TextColumn(width="large")},
    )
    if selected.selection.rows:
        st.text(current_page.iloc[selected.selection.rows[0]]["帖子原文"])
    st.download_button(
        "下载当前筛选结果 CSV", display.to_csv(index=False).encode("utf-8-sig"),
        file_name="vote_classifier_posts.csv", mime="text/csv",
    )


def main() -> None:
    config = load_config()
    weak_path = resolve_project_path(config["data"]["weak_labeled_path"])
    summary_path = weak_path.with_name(f"{weak_path.stem}_summary.json")
    st.title("在线社区隐性叙事风险识别")
    st.caption("五个独立标注函数与基于投票的最终分类器")
    overview, inspector, final, weak = st.tabs([
        "项目总览", "标注函数检查", "最终分类器", "最终分类器（无人工标注）",
    ])
    with overview:
        show_project_overview(config, weak_path, summary_path)
    with inspector:
        show_function_inspector(summary_path, config)
    with final:
        show_final_classifier(config)
    with weak:
        show_weak_classifier(config, run_project_script, show_metrics)


if __name__ == "__main__":
    main()
