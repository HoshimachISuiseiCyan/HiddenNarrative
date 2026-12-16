"""按原文字符位置安全高亮预测及参考片段。"""
from html import escape


def highlighted(text: str, spans: list, reference: bool = False) -> str:
    """在原文位置插入标记，所有帖子内容均转义，保留换行和空格。"""
    parts = []
    previous = 0
    color = "#cce8fa" if reference else "#ffdb91"
    for start, end in spans:
        parts.append(escape(text[previous:start]))
        parts.append(f'<mark style="background:{color};color:#231b11;border-radius:3px;'
                     f'font-weight:650">{escape(text[start:end])}</mark>')
        previous = end
    parts.append(escape(text[previous:]))
    return '<div style="white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.8">' + "".join(parts) + '</div>'
