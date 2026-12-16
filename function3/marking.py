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
            content = f'<span style="border-bottom:2px dashed #cc8a26">{content}</span>'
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


# 浏览器使用 UTF-16 下标；在发回 Python 前转为 Unicode 码点，处理表情和 CRLF。
picker = st.components.v2.component(
    "post_spans",
    html="""<textarea aria-label="选择原文片段" readonly></textarea>
        <div><button class="add">标记选中文字</button><button class="clear">清空片段</button></div>
        <div class="tags"></div><small role="status"></small>""",
    css="""
    textarea {width:100%; box-sizing:border-box; padding:10px 12px; background:transparent;
        font:inherit; color:inherit; line-height:1.75; resize:vertical; border:1px solid #98a6b8; border-radius:8px;}
    button {font:inherit; color:inherit; background:transparent; padding:5px 12px;
        border:1px solid #a5b4c8; cursor:pointer; border-radius:7px; margin:5px 8px 2px 0}
    button:hover {border-color:#3277cd}
    .tags button {color:#c52940; font-weight:bold; overflow-wrap:anywhere; max-width:100%}
    small {color:#bf5715}""",
    js=r"""
    export default function({parentElement, data, setStateValue}) {
      const get = s => parentElement.querySelector(s);
      const area = get("textarea");
      const text = data.text;
      const chars = Array.from(text);
      const spans = data.spans;
      if (area.value !== text.replace(/\r\n?/g, "\n")) area.value = text;
      area.rows = Math.max(2, Math.min(8, Math.ceil(chars.length / 25) + 1));
      const offset = position => {
        let cursor = 0;
        for (let i=0; i<chars.length; i++) {
          if (cursor >= position) return i;
          if (chars[i] === "\r" && chars[i+1] === "\n") i++;
          cursor += chars[i].length;
        }
        return chars.length;
      };
      const send = next => setStateValue("spans", next);
      get(".add").onclick = () => {
        const start = offset(area.selectionStart), end = offset(area.selectionEnd);
        if (start === end) { get("small").textContent = "先在上面拖选一段原文。"; return; }
        const next = spans.filter(([a,b]) => b <= start || a >= end);
        next.push([start, end]);
        send(next.sort((a,b) => a[0]-b[0]));
      };
      get(".clear").onclick = () => send([]);
      get(".tags").replaceChildren();
      get("small").textContent = "";
      spans.forEach(([a,b],index) => {
        const chip = document.createElement("button");
        chip.textContent = chars.slice(a,b).join("") + " ×";
        chip.title = "移除此片段";
        chip.onclick = () => send(spans.filter((_,i) => i!==index));
        get(".tags").appendChild(chip);
      });
    }""")


def select_spans(text, initial, key):
    state = st.session_state.get(key, {})
    value = state.get("spans", initial)
    result = picker(key=key, data={"text": text, "spans": value},
                    default={"spans": initial}, on_spans_change=lambda: None)
    return result.spans if result.spans is not None else initial
