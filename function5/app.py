"""独立应用入口。每个函数只加载同目录的模型和训练数据。"""
import os
import sqlite3
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from review_data import TITLE, NUMBER, current_version, load_model
import review_store as store
from summary_ui import summary
from workbench import PAGES, browse, check

st.set_page_config(page_title=f"函数{NUMBER} · {TITLE}", layout="wide")
st.html("""<style>
.stMainBlockContainer{max-width:1320px;padding-top:3rem}
[data-testid="stSidebar"]{min-width:235px;max-width:265px}
[data-testid="stSidebar"] [role="radiogroup"]{gap:12px}
h1{font-size:1.9rem!important} h3{font-size:1.15rem!important}
[data-testid="stMetric"]{border:1px solid #8796b444;border-radius:12px;padding:14px}
</style>""")

with st.sidebar:
    st.caption(f"函数 {NUMBER}　/　独立识别")
    st.subheader(TITLE)
    page=st.radio("工作区",list(PAGES),label_visibility="collapsed")
    st.divider()
    st.caption("标注图例")
    st.html('<div style="line-height:2.3"><b style="color:#ce2943">红色粗体</b>　人工或参考片段<br>'
            '<span style="border:2px solid #3980dc;border-radius:5px;padding:2px">蓝框</span>　模型判断<br>'
            '<span style="border-bottom:2px dashed #cc8a26">黄色虚线</span>　自动标注位置</div>')
    st.caption("整帖分类用整帖蓝框。只有整帖标签时，红字仅用于人工补标的具体片段。" if NUMBER>=3
               else "模型可能圈出候选片段但整帖未命中，请同时核对投票。")
    if NUMBER==5:
        st.caption("正例为明确反偏见，命中投 0，其他投 -1。")

st.title(page if PAGES[page]!="check" else TITLE)
try:
    version=current_version()
    model=load_model(version) if version else None
    reviews=store.read_all()
    if notice:=st.session_state.pop("notice",None):
        st.success(notice)
    if PAGES[page]=="summary":
        summary(version,model,reviews)
    elif not model:
        st.info("请先在「训练与结果」完成首次训练。")
    elif PAGES[page]=="check":
        check(version)
    else:
        browse(PAGES[page],version,model,reviews)
except (OSError,ValueError,RuntimeError,sqlite3.Error) as exc:
    st.error(str(exc))
