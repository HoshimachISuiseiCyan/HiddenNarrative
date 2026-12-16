"""五个独立应用共用的审阅流程。各目录只读写本函数的数据、模型和结果。"""
import json

import pandas as pd
import streamlit as st

from review_data import (NUMBER, TARGET, TITLE, EXAMPLES, current_version, load_model, cache_key, dataset,
                         predictions, attribution)
import review_store as store
from marking import display, select_spans

LABELS = ["未命中", TARGET]
PAGES = {"检查帖子":"check", "人工与参考标签":"base" if NUMBER==2 else "train",
         "弱标签复核":"weak", "人工修正弱标签":"fixed", "测试集":"test", "训练与结果":"summary"}
if NUMBER != 2:
    PAGES["未标注池"] = "unlabeled"
if NUMBER != 1:
    PAGES["验证集"] = "dev"


def original_spans(row):
    if row.get("spans"):
        return row["spans"]
    if NUMBER != 4 or not row.get("annotation") or row.get("label") != 1:
        return []
    try:
        annotations = json.loads(row["annotation"])
    except (ValueError, TypeError):
        return []
    found = []
    for quad in annotations if isinstance(annotations, list) else []:
        if not isinstance(quad, dict) or quad.get("hateful") != "hate":
            continue
        groups = {g.strip() for g in quad.get("Group","").split(",")}
        if not groups.intersection({"Sexism","Region","Racism","LGBTQ"}):
            continue
        arg = quad.get("Argument")
        if arg and arg != "NULL" and row["text"].count(arg) == 1:
            start = row["text"].index(arg)
            found.append([start, start+len(arg)])
    return sorted(found)


def evidence(version, text, prediction, head="weak", manual=(), weak=()):
    if NUMBER < 3:
        display(text, manual, prediction["spans"], weak)
        return
    boxes = [[0,len(text)]] if prediction["vote"] != -1 else []
    display(text, manual, boxes, weak)
    st.caption("蓝框表示整帖命中。可进一步检查遮住哪段文字后，模型分数下降最多。")
    if st.button("查看模型关注片段", key="explain_"+store.identity(text)+head):
        spans, drop = attribution(version, text, head, float(prediction["score"]))
        if spans:
            display(text, manual, spans, weak)
            st.caption(f"遮挡蓝框片段后，分数下降 {drop:.4f}。这是分段遮挡估计，边界可能切开词语。")
        else:
            st.info("没有找到遮挡后能降低分数的片段。")


def check(version):
    for col, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        if col.button(name, use_container_width=True):
            st.session_state.post = example
    text = st.text_area("帖子原文", key="post", height=125, placeholder="粘贴一条完整的中文帖子")
    head = "weak"
    if NUMBER >= 3:
        head = st.radio("训练方式", ["weak","seed"], horizontal=True,
                        format_func=lambda h: "种子＋弱标签" if h=="weak" else "仅种子标注")
    if st.button("检查帖子", type="primary"):
        if not text.strip():
            st.info("请先输入正文。")
            return
        st.session_state.checked = (version, text, head)
    if st.session_state.get("checked") == (version,text,head):
        p = predictions(version, (text,), head)[0]
        model_result(p, load_model(version), head)
        evidence(version, text, p, head)


def model_result(p, model, head="weak"):
    vote = int(p["vote"])
    label = "弃权" if vote == -1 else ("未检出" if NUMBER==1 and vote==0 else TARGET)
    st.write(f"**模型判断　{label}**　·　投票 {vote}")
    if NUMBER == 2:
        low, high = model["cutoffs"]
        st.caption(f"攻击分 {p['harm_score']:.3f} / 门槛 {low:.3f}　·　改写分 {p['form_score']:.3f} / 门槛 {high:.3f}")
    elif NUMBER == 1:
        if p["score"] is not None:
            st.caption(f"最高片段分 {p['score']:.3f}　·　底座冒犯分 {p['offensive']:.3f}　·　单项 0 在融合时转为弃权")
    else:
        st.caption(f"整帖分数 {p['score']:.4f}　·　验证门槛 {model['cuts'][head]:.4f}")


def edit(row, prediction, fixed, version):
    token = store.identity(row["text"]) + (fixed or {}).get("revision","") + version
    initial = fixed if fixed else row
    weak = row.get("weak")
    if weak is None and not fixed:
        weak = int(prediction["vote"] == (0 if NUMBER == 5 else 1))
        row = dict(row, weak=weak, weak_spans=prediction["spans"])
        st.caption("未标注池的建议来自当前模型，尚未作为伪标签训练。")
    expected = fixed["revision"] if fixed else None
    suggested = int(fixed["label"] if fixed else weak)
    if NUMBER == 2:
        options = ["无攻击含义", "有攻击、没有伪装", "有攻击且有伪装"]
        default = 2 if suggested else int(initial.get("toxic",0))
    else:
        options = ["没有这类表达", "有"+TARGET]
        default = suggested
    choice = st.radio("我的判断", options, index=default, horizontal=True, key="choice"+token)
    label = int(choice == options[-1])
    toxic = int(choice != options[0]) if NUMBER==2 else None
    spans = []
    if label or (NUMBER==2 and not toxic):
        initial_spans = fixed["spans"] if fixed else row.get("weak_spans",[]) or prediction["spans"]
        if NUMBER==2:
            st.caption("标记改写位置。无害表情或谐音也可保留改写位置，攻击含义单独判定。")
        elif NUMBER==1:
            st.caption("请标出直接侮辱片段。可保留建议位置，或点击 × 移除。")
        else:
            st.caption("可选标出支撑判断的原文。该函数按整帖标签训练，片段用于人工核查。")
        st.caption("在下框拖选文字后点“标记选中文字”，可重复添加多段。")
        spans = select_spans(row["text"], initial_spans, "picker"+token)
        if spans:
            display(row["text"], spans, prediction.get("spans",[]))
    if st.button("更新人工修正" if fixed else "加入人工修正训练集", type="primary", key="save"+token,
                 use_container_width=True):
        if current_version() != version:
            raise ValueError("模型版本已更新，请刷新后再提交。")
        store.save(row, label, spans, number=NUMBER, toxic=toxic, expected=expected)
        st.session_state.notice = "已保存到「人工修正弱标签」。在「训练与结果」重训后生效。"
        st.rerun()
    if fixed and st.button("撤回这条修正", key="remove"+token):
        store.save(row, 0, [], number=NUMBER, expected=expected, remove=True)
        st.session_state.notice = "已撤回。下一次训练将按原始材料处理。"
        st.rerun()


def filter_rows(rows, split, records):
    reviewable = split in ("weak","unlabeled")
    fields = {"source":"来源", "kind":"改写类别", "strength":"参考强度", "topic":"话题",
              "groups":"身份类别", "result":"判断"}
    controls = st.columns([2,1,1])
    query = controls[0].text_input("搜索原文或编号", key="search"+split).strip().casefold()
    label = "全部"
    if split != "unlabeled":
        label = controls[1].selectbox("标签", ["全部","正例 1","反例 0"], key="label"+split)
    if reviewable:
        status = controls[2].selectbox("复核状态", ["待复核","全部","已复核"], key="status"+split)
        if status != "全部":
            rows = [r for r in rows if (store.identity(r["text"]) in records) == (status=="已复核")]
    elif split=="test":
        result = controls[2].selectbox("判断", ["全部","误报","漏报","命中","正确未命中","未计分","弃权"])
        if result=="弃权":
            rows = [r for r in rows if r.get("prediction",{}).get("vote")==-1]
        elif result!="全部":
            rows = [r for r in rows if r.get("result")==result]
    if label!="全部":
        rows = [r for r in rows if r.get("label")==int(label[-1])]
    if query:
        rows = [r for r in rows if query in r["text"].casefold() or query in str(r["id"]).casefold()]
    extra = {k:sorted({str(r[k]) for r in rows if r.get(k) not in ("",None)})
             for k in fields if k!="result"}
    with st.expander("更多筛选与完整数据"):
        for key, values in extra.items():
            if len(values)<2:
                continue
            if key=="groups":
                values=sorted({item for value in values for item in value.split(",")})
            selected=st.selectbox(fields[key], ["全部"]+values, key=split+key)
            if selected!="全部":
                rows=[r for r in rows if selected in str(r.get(key,"")).split(",")] if key=="groups" else [
                    r for r in rows if str(r.get(key))==selected]
        if rows:
            frame = pd.json_normalize(rows).rename(columns={
                "id":"编号","text":"原文","label":"标签","weak":"原弱标签","source":"来源","time":"修正时间",
                "spans":"参考区间","weak_spans":"弱标区间","prediction.vote":"模型票","prediction.spans":"模型框",
                "semantic_score":"语义教师分","char_score":"字符教师分","annotation":"人工四元组",
                "attitude":"原态度","original":"参考原写","toxic":"攻击含义",**fields})
            st.dataframe(frame, hide_index=True)
            st.download_button("导出筛选结果", frame.to_csv(index=False).encode("utf-8-sig"), TITLE+"_"+split+".csv")
    return rows


def reference(row, split, fixed):
    label = row.get("label")
    if split=="fixed":
        st.write(f"原弱标签 **{row['weak']}**　→　人工 **{label}**　·　{row['训练状态']}")
        st.caption(f"最后复核　{row['time'].replace('T',' ')}")
    elif split=="weak" or (NUMBER==2 and split in ("dev","test")):
        st.write(f"弱标签 **{label}**　·　{row.get('kind', '')}")
        if "semantic_score" in row:
            st.caption(f"语义教师 {row['semantic_score']:.3f}　·　字符教师 {row['char_score']:.3f}")
    elif split=="base":
        st.write(f"原帖攻击含义标注 **{label}**（与变体攻击分开记录）")
    elif label is not None:
        st.write(f"参考标签 **{label}**　·　{LABELS[int(label)]}")
    if fixed and split!="fixed":
        st.write(f"人工复核 **{fixed['label']}**　·　{fixed['time']}")
    if NUMBER==2 and row.get("toxic") is not None:
        st.caption("攻击含义：" + ("有" if row["toxic"] else "无"))
    if row.get("original"):
        st.text("参考原写　"+row["original"])
    if row.get("annotation"):
        with st.expander("查看原始四元组"):
            st.text(row["annotation"])
    for k, name in [("strength","强度"),("topic","话题"),("attitude","原始态度"),("groups","身份类别")]:
        if row.get(k) not in ("",None):
            st.caption(name+"　"+str(row[k]))


def move(key, delta):
    st.session_state[key] += delta


def browse(split, version, model, records):
    if split=="fixed":
        rows = sorted(records.values(), key=lambda r:r["time"], reverse=True)
    else:
        rows, _ = dataset(version, split, cache_key(split, model))
    if split=="base":
        st.info("原始语料提供整帖攻击含义标签。变体攻击的位置来自原写与改写自动对齐，见「弱标签复核」。")
    if split=="weak":
        st.caption("选择左侧帖子，在右侧确认或修改后加入训练集。切换复核状态为「全部」可查看已复核记录。")
    if split=="weak" and NUMBER==1 and "pseudo_rows" not in model:
        st.caption("旧模型只保存数量，以下按现有训练材料和原教师规则重建。重训后直接显示当轮快照。")
    if split=="test" and rows and "prediction" not in rows[0]:
        st.info("当前展示实时预测。请在「训练与结果」重新评估，再按误报或漏报筛选。")
    if split=="test" and NUMBER==2:
        st.caption("测试参考来自配对生成的弱标签。验证与测试材料只读。")
    if split=="fixed":
        st.caption(f"独立保存位置　{store.DB}")
        if rows:
            applied = model.get("review_versions", {})
            for r in rows:
                r["训练状态"] = "已用于本轮" if applied.get(store.identity(r["text"]))==r["revision"] else "待重训"
    if not rows:
        st.info("暂时没有记录。可在「弱标签复核」选中帖子，确认或纠正后加入。" if split=="fixed" else "此集合暂无样本。")
        return
    total=len(rows)
    rows=filter_rows(rows, split, records)
    if not rows:
        st.info("当前筛选没有匹配的帖子，请调整筛选条件。")
        return
    left,right=st.columns([1.12,1], gap="large")
    with left:
        st.caption(f"筛选后 {len(rows):,} / {total:,} 条　·　按序号跳转或点选下方帖子")
        index_key="index_"+split
        if st.session_state.get(index_key,1)>len(rows):
            st.session_state[index_key]=len(rows)
        nav=st.columns([1,1,1])
        pos=nav[1].number_input("帖子序号",1,len(rows),key=index_key,label_visibility="collapsed")
        nav[0].button("上一条",on_click=move,args=(index_key,-1),disabled=pos==1,use_container_width=True)
        nav[2].button("下一条",on_click=move,args=(index_key,1),disabled=pos==len(rows),use_container_width=True)
        start=(pos-1)//6*6
        page=rows[start:start+6]
        if NUMBER >= 3 and split == "fixed":
            pool, _ = dataset(version, "unlabeled", cache_key("unlabeled",model))
            scores = {r["text"]: r["prediction"] for r in pool if "prediction" in r}
            for r in page:
                if r["text"] in scores:
                    r["prediction"] = scores[r["text"]]
        if all("prediction" in r for r in page):
            preds=[r["prediction"] for r in page]
        else:
            with st.spinner("正在读取本页模型判断…"):
                preds=predictions(version, tuple(r["text"] for r in page))
        for index, (r,p) in enumerate(zip(page,preds),start+1):
            with st.container(border=True, gap="small"):
                a,b=st.columns([3,1])
                gold=r.get("label")
                fixed=records.get(store.identity(r["text"])) if split in ("weak","fixed","unlabeled") else None
                text=f"{index}　·　标签 {gold if gold is not None else '待标'}　·　模型票 {p['vote']}　{r.get('result','')}"
                if fixed:
                    text+=f"　人工 {fixed['label']}"
                a.caption(text)
                b.button("已选" if pos==index else "选择",key=f"choose_{split}_{index}",
                         disabled=pos==index,on_click=move,args=(index_key,index-pos))
                boxes = p["spans"] if NUMBER<=2 or p["vote"]==-1 else [[0,len(r["text"])]]
                display(r["text"],fixed["spans"] if fixed else original_spans(r),boxes,r.get("weak_spans",[]))
    row=rows[pos-1]
    p=preds[pos-1-start]
    editable=split in ("weak","fixed","unlabeled")
    fixed=records.get(store.identity(row["text"])) if editable else None
    with right, st.container(border=True):
        st.subheader(f"第 {pos} 条 · "+("人工复核" if editable else "标注对照"))
        st.caption(f"编号 {row['id']}　·　{row['source']}")
        reference(row, split, fixed)
        manual=fixed["spans"] if fixed else original_spans(row)
        evidence(version,row["text"],p,manual=manual,weak=row.get("weak_spans",[]))
        model_result(p,model)
        if "seed_vote" in row:
            st.caption(f"仅种子版投票 {row['seed_vote']}　·　分数 {row['seed_score']:.4f}")
        if editable:
            st.divider()
            edit(row,p,fixed,version)
        elif split in ("test","dev"):
            st.caption("评估集只读，无法加入训练。")
