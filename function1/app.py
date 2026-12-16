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
from posts import PAGES, browse, check

st.set_page_config(page_title=f"函数{NUMBER} · {TITLE}", layout="wide")
st.html("""<style>
.stMainBlockContainer{max-width:1600px;padding:4.3rem 3% 2rem}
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
    st.html('<div style="line-height:2.4">'
            '<span style="text-decoration:underline double #8652cc 2px;text-underline-offset:4px">双下划线</span>　弱标签片段<br>'
            '<b style="color:#d02e49">红色粗体</b>　人工或参考片段<br>'
            '<span style="background:#16b99838;border-radius:3px">绿色底纹</span>　未提交的片段<br>'
            '<span style="border:2px solid #3980dc;border-radius:5px;padding:2px">蓝框</span>　模型预测</div>')
    st.caption("拖选原文可标多段，点已选片段可移除。提交后，人工修正在下次重训时生效。")
    st.caption("模型票 1 表示直接侮辱，0 表示未检出，-1 表示弃权。")

if PAGES[page] != "posts":
    st.title(TITLE if PAGES[page] == "check" else page)
try:
    version=current_version()
    model=load_model(version) if version else None
    reviews=store.read_all()
    if notice:=st.session_state.pop("notice",None):
        st.success(notice)
    if message := st.session_state.pop("post_message", None):
        st.toast(message, icon="✅")
    if error := st.session_state.pop("post_error", None):
        st.error(error)
    if PAGES[page]=="summary":
        summary(version,model,reviews)
    elif not model:
        st.info("请先在「训练与结果」完成首次训练。")
    elif PAGES[page]=="check":
        check(version)
    else:
        browse(version,model,reviews)
except (OSError,ValueError,RuntimeError,sqlite3.Error) as exc:
    st.error(str(exc))

