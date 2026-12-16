"""参考区间和模型区间分别渲染；按原文位置处理重叠、重复词与表情。"""
from html import escape
import streamlit as st


def marked(text, manual=(), boxes=(), weak=()):
    edges = {0, len(text)}
    for intervals in (manual, boxes, weak):
        for left, right in intervals:
            edges.update([left, right])
    parts = []
    ordered = sorted(edges)
    for a, b in zip(ordered, ordered[1:]):
        content = escape(text[a:b])
        if any(x <= a < y for x, y in weak):
            content = f'<span style="text-decoration:underline double #8652cc 2px;text-underline-offset:4px">{content}</span>'
        if any(x <= a < y for x, y in manual):
            content = f'<strong style="color:#ce2943;font-weight:800">{content}</strong>'
        if any(x == a for x, _ in boxes):
            parts.append('<span style="border:2px solid #3980dc;border-radius:5px;padding:2px 1px;'
                         'box-decoration-break:clone;-webkit-box-decoration-break:clone">')
        parts.append(content)
        if any(y == b for _, y in boxes):
            parts.append("</span>")
    return ('<div style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:18px;line-height:2.1;'
            'padding:8px 0">' + "".join(parts) + "</div>")


def display(text, manual=(), boxes=(), weak=()):
    st.html(marked(text, manual, boxes, weak))
