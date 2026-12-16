"""无人工标注版独立页面。"""

import streamlit as st

from src.evaluation.weak_classifier import load_weak_test_result
from src.labeling.learned_functions import FUNCTIONS
from src.models.weak_text_classifier import load_weak_classifier, predict_text
from src.utils import resolve_project_path


def show_weak_classifier(config: dict, run_script, show_metrics) -> None:
    st.subheader("最终分类器（无人工标注）")
    st.caption("已有五票经多数融合生成训练标签，分类器从帖子原文学会预测 0 或 1。")
    source = st.radio("弱标签训练数据", ["共享投票快照", "批量投票 CSV"], horizontal=True)
    weak_path = resolve_project_path(config["data"]["weak_labeled_path"])
    if source == "批量投票 CSV":
        st.caption(str(weak_path))
    if st.button("训练无人工标注版", type="primary"):
        with st.spinner("正在读取已有五票、生成弱标签并训练…"):
            args = ("--input", str(weak_path)) if source == "批量投票 CSV" else ()
            success, output = run_script("train_weak_classifier.py", *args)
        (st.success if success else st.error)(output)

    try:
        bundle = load_weak_classifier(config)
    except FileNotFoundError as error:
        st.info(str(error))
        return
    report = bundle["report"]
    st.caption(f"本次来源 · {bundle['origin']}")
    columns = st.columns(4)
    columns[0].metric("训练样本", f"{report['training_count']:,}")
    columns[1].metric("非风险弱标签", f"{report['train_safe']:,}")
    columns[2].metric("风险弱标签", f"{report['train_risk']:,}")
    columns[3].metric("弃权跳过", f"{report['train_abstentions']:,}")
    if report["weak_agreement"] is not None:
        st.caption(
            f"留出 {report['test_count']:,} 条，"
            f"其中 {report['test_with_label']:,} 条有弱标签，一致率 {report['weak_agreement']:.2%}。"
            "该指标衡量和融合弱标签的接近程度。"
        )

    show_manual_test(config, bundle, run_script, show_metrics)

    st.subheader("检查新帖")
    with st.form("weak_classifier_prediction"):
        text = st.text_area("待识别的帖子原文")
        submitted = st.form_submit_button("用无人工标注版预测")
    if submitted:
        if text.strip():
            prediction = predict_text(bundle, text)
            st.metric("无人工标注版判断", str(prediction))
            st.caption("风险" if prediction else "非风险")
        else:
            st.warning("请输入帖子正文。")

    st.subheader("弱标签数据")
    rows = bundle["dataset"]
    view = st.radio("查看样本", ["训练使用", "留出测试", "弃权", "全部"], horizontal=True)
    if view == "训练使用":
        rows = rows[rows["split"].eq("train") & rows["weak_label"].isin([0, 1])]
    elif view == "留出测试":
        rows = rows[rows["split"].eq("test")]
    elif view == "弃权":
        rows = rows[rows["weak_label"].eq(-1)]

    names = {
        "id": "编号", "text": "帖子原文", "source": "来源", "split": "划分",
        "weak_label": "融合弱标签", "prediction": "测试集预测",
        **{name: spec.title for name, spec in FUNCTIONS.items()},
    }
    table = rows.rename(columns=names)
    st.caption(f"共 {len(table):,} 条 · 表格显示前 200 条")
    st.dataframe(table.head(200), hide_index=True, height=420)
    st.download_button(
        "下载所选弱标签数据 CSV", table.to_csv(index=False).encode("utf-8-sig"),
        file_name="weak_classifier_posts.csv", mime="text/csv",
    )


def show_manual_test(config: dict, bundle: dict, run_script, show_metrics) -> None:
    """用人工判定展示最新模型的整体效果和逐条错误。"""
    st.divider()
    st.subheader("人工测试")
    st.caption("测试使用共享快照里留出的人工测试帖。人工标签用于评分。")
    if st.button("运行人工测试"):
        with st.spinner("正在预测测试帖并与人工标注对照…"):
            success, output = run_script("evaluate_weak_classifier.py")
        (st.success if success else st.error)(output)

    result = load_weak_test_result(config, bundle)
    if result is None:
        st.info("点击「运行人工测试」查看当前模型的测试结果。")
        return

    metrics = result["metrics"]
    sources = "、".join(sorted(result["predictions"]["source"].unique()))
    st.caption(f"来源 {sources} · 测试 {metrics['test_sample_count']:,} 条")
    if result["excluded_count"]:
        st.caption(f"排除与弱标签训练集正文重复的帖子 {result['excluded_count']:,} 条。")
    if "demo_only" in result["predictions"]["source"].values:
        st.warning("此测试含 demo_only 示例，指标用于验证流程。")
    show_metrics(metrics)
    confusion = metrics["confusion_matrix"]
    st.caption(f"误报 {confusion[0][1]:,} 条 · 漏报 {confusion[1][0]:,} 条")

    st.write("逐帖测试结果")
    category = st.selectbox("筛选测试结果", ["全部", "误报", "漏报", "正确"])
    rows = result["predictions"]
    if category != "全部":
        rows = rows[rows["result"].eq(category)]
    table = rows.rename(columns={
        "id": "帖子编号", "text": "帖子原文", "source": "来源",
        "label": "人工标注", "prediction": "模型预测", "result": "结果",
    })
    st.caption(f"共 {len(table):,} 条 · 表格显示前 200 条")
    st.dataframe(table.head(200), hide_index=True, height=420)
    st.download_button(
        "下载所选人工测试结果 CSV", table.to_csv(index=False).encode("utf-8-sig"),
        file_name="weak_classifier_manual_test.csv", mime="text/csv",
    )
