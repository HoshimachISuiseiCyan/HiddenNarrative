"""结果页把模型、复核量和同一测试集上前后的变化放在一起。"""
import pandas as pd
import streamlit as st
from review_data import (TITLE, cache_key, dataset, files, stats as post_stats,
                         save_history, signature)
import review_store as store
import training_ui


def breakdown(stats,rows):
    sp=stats["spans"]
    hits,n,total=sp["hits"],sp["proposed"],sp["expected"]
    st.write(f"片段边界完全一致 {hits} 个，模型圈出 {n} 个，参考共 {total} 个。")
    st.caption(f"片段 F1 {2*hits/max(1,n+total):.2%}　·　训练中未出现过的缩写片段命中 {sp['unseen_hits']}/{sp['unseen_total']}　·　整帖弃权 {stats['abstain']} 条。")
    batches = (
        ("原测试集", [r for r in rows if not str(r["id"]).startswith("v3-")]),
        ("第三批新增", [r for r in rows if str(r["id"]).startswith("v3-")]))
    if all(part for _,part in batches):
        st.dataframe([{"测试批次":name,"数量":m["n"],"命中":m["tp"],"误报":m["fp"],"漏报":m["fn"],
                       "精确率":f"{m['precision']:.2%}","召回率":f"{m['recall']:.2%}","F1":f"{m['f1']:.2%}"}
                      for name,part in batches for m in [post_stats(part)]],hide_index=True)
    st.dataframe([{"测试来源":group,"数量":m["n"],"命中":m["tp"],"误报":m["fp"],
                   "漏报":m["fn"],"弃权":m["abstain"],"精确率":f"{m['precision']:.2%}",
                   "召回率":f"{m['recall']:.2%}","F1":f"{m['f1']:.2%}"} for group,m in stats["groups"].items()],hide_index=True)
    st.caption("整帖弃权按未检出。测试包括微博、贴吧、知乎、B 站、PCR 子集和首版构造对照。包含助手转标及原标签迁移，尚无独立人工双标。纯负例分组可看误报数。")

def summary(version, model, reviews):
    applied=model.get("review_versions",{}) if model else {}
    current=store.versions(reviews)
    changes=sum(applied.get(k)!=current.get(k) for k in applied.keys() | current.keys())
    st.caption(f"当前版本　{version[:24] or '尚未训练'}　·　模型已采用 {len(applied)} 条人工复核　·　待生效人工变更 {changes} 条")
    if training_ui.panel(version, model):
        return
    if model:
        st.caption(f"CNMBERT · 冻结底座　|　本轮 {model['candidates']:,} 个候选　|　验证 {model['dev_n']} 条　|　验证 F1 {model['dev_f1']:.2%}　|　原始决策值门槛 {model['cut']:.2f}")
        rows, stats=dataset(version,"test",cache_key("test",model))
        if stats:
            history=save_history(version,stats,signature(files("test")),model)
            previous=next((v for v in history if v["version"]!=version),None)
            st.subheader(f"留出测试 · {stats['n']:,} 条")
            for col, name, key in zip(st.columns(4),["F1","精确率","召回率","准确率"],["f1","precision","recall","accuracy"]):
                delta=f"{(stats[key]-previous[key])*100:+.2f} 个百分点" if previous else None
                col.metric(name, f"{stats[key]:.2%}",delta)
            st.write(f"**命中 {stats['tp']}**　·　误报 {stats['fp']}　·　漏报 {stats['fn']}　·　正确未命中 {stats['tn']}")
            st.caption("精确率看命中有多少正确，召回率看正例找回多少。到「测试集」筛选误报、漏报并核对原文。")
            breakdown(stats,rows)
            control=model.get("seed_comparison",{})
            if control.get("test_key")==signature(files("test")):
                st.subheader("弱监督对照")
                st.caption("两组使用同一底座、验证集和测试集，分别在验证集上选门槛。仅对比，当前运行加入弱标签的模型。")
                st.dataframe([{"训练材料":name,"命中":m["tp"],"误报":m["fp"],"漏报":m["fn"],
                               "精确率":f"{m['precision']:.2%}","召回率":f"{m['recall']:.2%}","F1":f"{m['f1']:.2%}"}
                             for name,m in (("参考与人工修正",control["metrics"]),("再加弱标签",stats))],hide_index=True)
            if len(history)>1:
                st.caption("变化量对比相同测试文件的上一个记录版本。")
                with st.expander("历次训练结果"):
                    st.dataframe(pd.DataFrame(history).rename(columns={"version":"模型版本","reviewed":"已用修正",
                        "precision":"精确率","recall":"召回率","accuracy":"准确率","tp":"命中","fp":"误报","tn":"正确未命中","fn":"漏报"}),hide_index=True)
            data=pd.json_normalize(rows).to_csv(index=False).encode("utf-8-sig")
            st.download_button("下载完整逐帖结果",data,TITLE+"测试结果.csv","text/csv")
        else:
            st.info("当前版本还没有配套测试报告，请重新评估。")
