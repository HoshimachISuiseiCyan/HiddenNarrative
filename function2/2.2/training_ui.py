"""函数 2.2 训练清单、后台任务进度和本轮实际采用量。"""
from collections import Counter
import json
from time import time

import pandas as pd
import streamlit as st

import training_job as jobs
import training_plan as plans
from review_data import evaluate_now

TRAIN_LABEL = "使用参考标注、弱标签和人工修正重新训练"


@st.fragment(run_every=2)
def monitor(run):
    state = jobs.status()
    if state.get("run") != run or state.get("state") != "running":
        st.rerun()
    elapsed = int(time() - state["started"])
    st.progress(state["percent"], text=f"{state['percent']}%　{state['text']}　·　已用 {elapsed//60} 分 {elapsed%60} 秒")
    st.caption("后台训练中，可切页或刷新。进度按阶段估算，特征提取按实际完成条数更新。训练期间新增的标注下次生效。")


def actual_counts(model):
    if not model or not model.get("training_run"):
        return {}
    if "training_counts" in model:
        return model["training_counts"]
    corrected = len(model.get("review_versions", {}))
    imported = model.get("pool_used", 0)
    return {plans.BASE: model["seed_count"] - corrected, plans.FIX: corrected, plans.POOL: imported,
            plans.TEACHER: model["pseudo_positive"] + model["pseudo_negative"] - imported}


def manifest_view(entries, title, key):
    with st.expander(title, on_change="rerun") as box:
        if not box.open:
            return
        a, b, c = st.columns([1.25, 1, 2])
        kind = a.selectbox("样本类别", ["全部", *plans.KINDS], key=key+"_kind")
        mode = b.selectbox("采用状态", ["全部", "采用", "跳过"], key=key+"_mode")
        query = c.text_input("搜索编号、原文或来源", key=key+"_search").strip().casefold()
        items = []
        for r in entries:
            status = "跳过" if r["skip"] else "采用"
            if kind not in ("全部", r["kind"]) or mode not in ("全部", status):
                continue
            if query and not any(query in str(r[k]).casefold() for k in ("id","text","source")):
                continue
            items.append({"状态":status, "类别":r["kind"], "编号":r["id"], "标签":r["label"],
                          "权重":0 if r["skip"] else r["weight"], "原文":r["text"],
                          "标注片段":" | ".join(r["text"][i:j] for i,j in r["spans"]),
                          "片段区间":json.dumps(r["spans"]), "跳过原因":r["skip"], "来源":r["source"],
                          "分组":r.get("pool_group",""), "预测版本":r.get("pool_version","")})
        if not items:
            st.caption("当前筛选没有匹配的帖子。")
            return
        frame = pd.DataFrame(items)
        st.caption(f"匹配 {len(frame):,} 条")
        st.dataframe(frame, hide_index=True, width="stretch", height=340)
        st.download_button("下载筛选后的训练清单", frame.to_csv(index=False).encode("utf-8-sig"),
                           key+".csv", "text/csv", key=key+"_download")


def recorded(run):
    path = jobs.JOBS / run / "manifest.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def panel(version, model):
    state = jobs.status()
    active = state.get("state") == "running"
    if active:
        monitor(state["run"])
    elif state.get("state") == "failed":
        st.error(f"上次训练未完成。{state['text']}　日志位于 results/训练清单/{state['run']}/train.log")
    elif model and model.get("training_run") and version == state.get("version"):
        elapsed = round(state["ended"] - state["started"])
        st.success(f"{state['text']}，用时 {elapsed//60} 分 {elapsed%60} 秒。")
    plan = plans.build(model)
    # 已完成清单展示实际选出的权重，训练前不将初始值当成最终值。
    same = model and model.get("training_digest") == plan["digest"]
    weight = model.get("weak_weight") if same else None
    entries = [dict(r,weight=weight) if r["kind"] in (plans.POOL,plans.TEACHER) else r
               for r in plan["entries"]]
    planned = plans.counts(entries)
    old = actual_counts(model)
    total = sum(planned.values())
    skipped = Counter(r["skip"] for r in entries if r["skip"])
    st.subheader(f"训练清单 · 预计采用 {total:,} 条")
    st.caption(f"验证集 {len(plan['dev']):,} 条　·　带参考标签的测试集 {plan['test_count']:,} 条　·　"
               f"未标注池 {plan['pool_count']:,} 条（含弱标签原帖，训练去重）")
    if plan["with_original_votes"]:
        st.caption(f"参考训练中有 {plan['with_original_votes']:,} 条保留微博三人欺凌投票。"
                   "谐音位置由 AI 复核，其他参考负例包含筛选和迁移结果，尚未由人工逐条圈词。")
    extra = sum(r["source"] == "对照 · AI 编写" and not r["skip"] for r in entries)
    if extra:
        st.caption(f"训练侧含 {extra} 条 AI 编写的字面义、转述和劝阻等负例，可按来源单独筛选。")
    labels = Counter((r["kind"], r["label"]) for r in entries if not r["skip"])
    sizes = Counter(r["kind"] for r in entries)
    table = [{"样本类别":kind, "当前模型已用":old.get(kind,0), "本次候选":sizes[kind],
              "跳过":sizes[kind]-planned.get(kind,0), "本次采用":planned.get(kind,0),
              "正例":labels[kind,1], "负例":labels[kind,0],
              "权重":"1.00" if kind in (plans.BASE,plans.FIX) else
                    ("验证集选择" if weight is None else f"{weight:.2f}")} for kind in plans.KINDS]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    note = "　·　".join(f"{reason} {count:,} 条" for reason,count in skipped.items())
    if not total:
        message = "暂无训练材料"
    elif model and model.get("training_digest") == plan["digest"]:
        message = "当前模型已使用这份清单"
    elif active and state["digest"] == plan["digest"]:
        message = "正在按这份清单训练"
    else:
        message = "新清单待训练" if not active else "材料已变动，以下是下一次训练清单"
    st.caption(f"{message}　·　当前模型已用 {sum(old.values()):,} 条" + ("　·　"+note if note else ""))
    manifest_view(entries, "查看本次逐帖清单、跳过原因与导出", "planned")
    if active and state["digest"] != plan["digest"]:
        locked = recorded(state["run"])
        if locked:
            manifest_view(locked, "查看正在训练的清单", "running")
    if model and model.get("training_run"):
        run = model["training_run"]
        saved = recorded(run)
        if saved:
            manifest_view(saved, "查看当前模型实际训练清单", "actual_"+run)
    problem = plans.missing(plan)
    if problem:
        st.info(problem)
    a,b = st.columns([2.3,1])
    if a.button(TRAIN_LABEL, type="primary", key="train_existing", width="stretch", disabled=active or bool(problem)):
        jobs.start(version, plan["digest"])
        st.rerun()
    if b.button("重新评估当前模型", key="eval_only", disabled=active or not plan['test_count'], width="stretch"):
        with st.spinner("正在逐帖运行本地模型，完成前请停留在此页…"):
            evaluate_now(version, model)
        st.session_state.notice = "已重新评估。模型和训练清单未变。"
        st.rerun()
    st.caption("重训学习读音对应关系和片段语境。验证集选择弱标权重与判定门槛，完成留出测试后切换版本。Qwen 权重固定，只在有歧义时参与复核。")
    return active

