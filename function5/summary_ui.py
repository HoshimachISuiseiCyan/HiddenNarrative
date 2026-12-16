"""结果页把模型、复核量和同一测试集上前后的变化放在一起。"""
import pandas as pd
import streamlit as st
from review_data import (NUMBER, TITLE, cache_key, dataset, evaluate, files, report_folder,
                         save_history, signature, train_model)
import review_store as store


def metric_row(label, report):
    return {"训练方式":label, **{k:f"{report[v]:.2%}" for k,v in
            [("精确率","precision"),("召回率","recall"),("F1","f1"),("准确率","accuracy"),("投票覆盖率","coverage")]}}


def breakdown(stats, rows):
    if NUMBER == 1:
        spans=stats["spans"]
        hits, n, total = spans["hits"], spans["proposed"], spans["expected"]
        st.write(f"片段边界完全一致 {hits} 个，模型圈出 {n} 个，参考共 {total} 个。")
        st.caption(f"片段精确率 {hits/max(n,1):.2%}　召回率 {hits/max(1,total):.2%}　F1 {2*hits/max(1,n+total):.2%}　"
                   f"未见表达命中 {spans['unseen_hits']}/{spans['unseen_total']}　明确投票中正确 {spans['correct']}/{spans['covered']}")
        st.caption("上方按整帖命中计算，弃权按未检出处理。缺少参考标注、重复或训练用过的帖子不计分。")
    elif NUMBER == 2:
        st.caption("参考答案为自动配对生成的弱标签。")
        benign=[r for r in rows if r["kind"]!="原写" and not r["label"]]
        st.write(f"无害改写误报 {sum(r['result']=='误报' for r in benign)} / {len(benign)}")
        st.dataframe([metric_row(k,v) for k,v in stats["by_kind"].items()],hide_index=True)
    else:
        details=stats["details"]
        st.dataframe([metric_row("仅种子标注",details["seed"]),metric_row("种子＋弱标签",stats)],hide_index=True)
        if NUMBER==5:
            st.caption("正例为反偏见表达。投 0 视作命中，弃权按未检出处理。")
            st.dataframe([{"话题":k,"正例":v["tp"]+v["fn"],"命中":v["tp"],"漏报":v["fn"],"误报":v["fp"]}
                          for k,v in details["by_topic"].items()],hide_index=True)
        else:
            mapping={"Region":"地域","Sexism":"性别","Racism":"种族","LGBTQ":"性少数"}
            groups=details.get("by_group", details.get("by_strength",{}))
            st.write("各类检出　"+"　".join(f"{mapping.get(k,k+' 级')} {v['hits']}/{v['n']}" for k,v in groups.items()))
            st.caption("同一帖子可以涉及多个身份。" if NUMBER==4 else "0 级检出属于误报。")


def summary(version, model, reviews):
    applied=model.get("review_versions",{}) if model else {}
    current=store.versions(reviews)
    changes=sum(applied.get(k)!=current.get(k) for k in applied.keys() | current.keys())
    st.caption(f"当前版本　{version[:24] or '尚未训练'}　·　模型已采用 {len(applied)} 条人工复核　·　待生效变更 {changes} 条")
    if model:
        if NUMBER==1:
            st.write(f"种子 {model['seed_count']} 条，伪正例 {model['pseudo_positive']} 条，伪负例 {model['pseudo_negative']} 条。")
        elif NUMBER==2:
            st.write(f"训练 {model['train_n']} 条，验证 {model['dev_n']} 条。攻击与改写门槛分别为 {model['cutoffs'][0]:.3f}、{model['cutoffs'][1]:.3f}。")
        else:
            st.write(f"种子 {model['seed_n']} 条，未标注池 {model['pool_n']} 条。采用伪正例 {model['pos']} 条、伪负例 {model['neg']} 条。")
            st.caption(f"弱监督版验证 F1 {model['dev']['weak']['f1']:.4f}　·　投票门槛 {model['cuts']['weak']:.4f}")
        rows, stats=dataset(version,"test",cache_key("test",model))
        if stats:
            history=save_history(version,stats,signature(files("test")),model)
            previous=next((v for v in history if v["version"]!=version),None)
            st.subheader(f"独立测试 · {stats['n']:,} 条")
            for col, name, key in zip(st.columns(4),["F1","精确率","召回率","准确率"],["f1","precision","recall","accuracy"]):
                delta=f"{(stats[key]-previous[key])*100:+.2f} 个百分点" if previous else None
                col.metric(name, f"{stats[key]:.2%}",delta)
            st.write(f"**命中 {stats['tp']}**　·　误报 {stats['fp']}　·　漏报 {stats['fn']}　·　正确未命中 {stats['tn']}")
            st.caption("精确率看命中有多少正确，召回率看正例找回多少。到「测试集」筛选误报、漏报并核对原文。")
            breakdown(stats,rows)
            if len(history)>1:
                st.caption("变化量对比相同测试文件的上一个记录版本。")
                with st.expander("历次训练结果"):
                    st.dataframe(pd.DataFrame(history).rename(columns={"version":"模型版本","reviewed":"已用修正",
                        "precision":"精确率","recall":"召回率","accuracy":"准确率","tp":"命中","fp":"误报","tn":"正确未命中","fn":"漏报"}),hide_index=True)
            if NUMBER==1:
                data=pd.json_normalize(rows).to_csv(index=False).encode("utf-8-sig")
            else:
                data=(report_folder(model)/("test_predictions.csv" if NUMBER==2 else "posts.csv")).read_bytes()
            st.download_button("下载完整逐帖结果",data,TITLE+"测试结果.csv","text/csv")
        else:
            st.info("当前版本还没有配套测试报告，请重新评估。")
    st.divider()
    st.caption("保存人工修正后，在这里重训即可生效。重训只读训练材料，评估时才计算测试指标。")
    a,b=st.columns(2)
    training=a.button("使用人工修正重训并测试", type="primary", use_container_width=True)
    testing=b.button("重新评估当前模型", disabled=not model, use_container_width=True)
    if training or testing:
        with st.spinner("正在重新训练并评估…" if training else "正在评估…"):
            if training:
                train_model()
            else:
                evaluate(model)
            dataset.clear()
        st.session_state.notice="训练完成，已切换到新模型。" if training else "已更新测试结果。"
        st.rerun()
