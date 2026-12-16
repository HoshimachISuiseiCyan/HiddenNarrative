// Drafts are per model, source and review revision. Only explicit submissions go to Python.
const drafts = new Map();
let scrollToList = false;

function node(tag, className, text) {
  const el = document.createElement(tag);
  el.className = className;
  if (text != null) el.textContent = text;
  return el;
}

function button(label, handler, cls = "", disabled = false) {
  const el = node("button", cls, label);
  el.type = "button";
  el.disabled = disabled;
  el.onclick = handler;
  return el;
}

function pager(data, send) {
  const { number, pages, start, count, total, items } = data;
  const bar = node("nav", "pager");
  bar.setAttribute("aria-label", "帖子分页");
  const range = (start+1) + "–" + (start+items.length) + " / " + count + " 条";
  bar.append(node("span", "count", range + (total === count ? "" : "（共 " + total + " 条）")));
  const go = n => {
    if (n === number || n < 1 || n > pages) return;
    scrollToList = true;
    send({kind:"page", number:n});
  };
  bar.append(button("上一页", () => go(number-1), "", number === 1));
  let last = 0;
  for (let n=1; n<=pages; n++) {
    if (pages > 7 && n > 2 && n < pages && Math.abs(n-number) > 2 &&
        !(number <= 3 && n <= 5)) continue;
    if (last+1 < n) bar.append(node("span", "ellipsis", "…"));
    const page = button(n, () => go(n), n === number ? "current" : "", n === number);
    page.setAttribute("aria-label", "第 " + n + " 页");
    if (n === number) page.setAttribute("aria-current", "page");
    bar.append(page);
    last = n;
  }
  bar.append(button("下一页", () => go(number+1), "", number === pages));
  if (pages > 7) {
    const form = node("form", "jump");
    const input = node("input", "");
    input.type = "number";
    input.min = 1;
    input.max = pages;
    input.required = true;
    input.setAttribute("aria-label", "跳转页码");
    const submit = node("button", "", "跳转");
    form.append(input, submit);
    form.onsubmit = event => { event.preventDefault(); go(input.valueAsNumber); };
    bar.append(form);
  }
  return bar;
}

// Render from code-point offsets, keeping all text nodes in the original order.
function highlight(body, item, spans, editable, editing = false) {
  const chars = Array.from(item.text);
  const edges = new Set([0, chars.length, ...item.symbols.flat(), ...item.boxes.flat(), ...item.weak.flat(), ...spans.flat()]);
  const points = [...edges].sort((a,b) => a-b);
  body.replaceChildren();
  for (let i=1; i<points.length; i++) {
    const a = points[i-1], b = points[i];
    const part = node("span", "", chars.slice(a,b).join(""));
    if (editable && item.symbols.some(([x,y]) => x === a && y === b)) {
      part.classList.add("symbol");
      part.dataset.start = a;
      part.dataset.end = b;
      part.title = "点选此表情";
      part.setAttribute("role", "button");
      part.setAttribute("aria-label", "选择表情 " + part.textContent + "，位置 " + a);
      part.setAttribute("aria-pressed", spans.some(([x,y]) => x === a && y === b));
      part.tabIndex = 0;
      part.onkeydown = event => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        window.getSelection()?.removeAllRanges();
        part.dispatchEvent(new MouseEvent("mouseup", {bubbles:true, button:0}));
        body.querySelector('[data-start="' + a + '"]')?.focus();
      };
    }
    const index = spans.findIndex(([x,y]) => x <= a && a < y);
    if (index >= 0) {
      part.classList.add(editing ? "draft" : "human");
      if (editable) {
        part.dataset.span = index;
        part.title = "点击移除此段";
      }
    }
    if (item.weak.some(([x,y]) => x <= a && a < y)) part.classList.add("weak");
    const box = item.boxes.find(([x,y]) => x <= a && a < y);
    if (box) {
      part.classList.add("model");
      if (box[0] === a) part.classList.add("left");
      if (box[1] === b) part.classList.add("right");
    }
    body.append(part);
  }
}

function selectedRange(body) {
  const selection = window.getSelection();
  if (!selection || selection.isCollapsed) return null;
  const range = selection.getRangeAt(0);
  if (!body.contains(range.commonAncestorContainer)) return null;
  // The browser uses UTF-16 offsets. Python counts Unicode code points.
  const prefix = document.createRange();
  prefix.selectNodeContents(body);
  prefix.setEnd(range.startContainer, range.startOffset);
  const start = Array.from(prefix.toString()).length;
  const end = start + Array.from(range.toString()).length;
  selection.removeAllRanges();
  return start < end ? [start, end] : null;
}

function post(item, index, data, send) {
  const row = node("article", "post");
  const main = node("div", "content");
  const meta = node("div", "meta");
  meta.append(node("span", "serial", "#" + (data.start+index+1)));
  for (const value of item.info) meta.append(node("span", "", value));
  if (item.vote != null) {
    const vote = node("span", "vote", "模型票 " + item.vote);
    vote.title = "1 表情替换攻击，0 未检出，-1 弃权";
    meta.append(vote);
    if (item.score != null) meta.append(node("span", "score",
      "片段 " + item.score.toFixed(3)));
  }
  if (item.revision) {
    const reviewed = node("span", "reviewed", (item.confirmed ? "已确认原标注 · 人工 " : "人工 ") + item.label);
    reviewed.title = "最后复核 " + item.time;
    meta.append(reviewed);
  }
  const body = node("div", "original");
  main.append(meta, body);
  row.append(main);
  if (!data.editable) {
    highlight(body, item, item.spans, false);
    return row;
  }

  const id = [data.version, data.split, item.key].join("/");
  if (drafts.get(id)?.revision !== item.revision) drafts.delete(id);
  // Only the explicit submit action can accept a teacher suggestion.
  const suggestion = !item.revision && (item.weak_label === 0 || item.weak_label === 1)
    ? {label:item.weak_label, spans:item.weak} : null;
  const initial = {label:item.label, spans:item.spans};
  let draft = drafts.get(id)?.value || initial;
  const action = {index, key:item.key, revision:item.revision, version:data.version, split:data.split};
  const tools = node("div", "tools");
  const choices = node("div", "choices");
  const positive = button("有表情替换攻击", () => change(1, draft.spans.length ? draft.spans :
    (item.spans.length ? item.spans : suggestion?.spans || [])));
  const negative = button("无表情替换攻击", () => change(0, []));
  choices.append(positive, negative);
  const save = button(item.revision ? "更新标注" : "丢回训练集", () =>
    send({...action, kind:"save", ...draft}), "save");
  const confirm = suggestion && button("完全正确并丢回", () =>
    send({...action, kind:"confirm", ...suggestion}), "confirm");
  const status = node("div", "status");
  status.setAttribute("role", "status");
  const reset = button("还原", () => { drafts.delete(id); draft = initial; paint(); }, "link");
  const undo = button("退回待复核", () => send({...action, kind:"remove"}), "link");
  undo.title = "撤回已保存的人工修正，恢复原始材料";
  const submissions = node("div", "submissions");
  submissions.append(save);
  if (confirm) {
    submissions.append(confirm);
    tools.classList.add("review");
  }
  tools.append(choices, submissions);
  if (item.revision) tools.append(undo);
  row.append(tools);
  main.append(status);

  function paint() {
    const editing = drafts.has(id);
    highlight(body, item, draft.spans, true, editing);
    positive.setAttribute("aria-pressed", draft.label === 1);
    negative.setAttribute("aria-pressed", draft.label === 0);
    const needsSpan = draft.label === 1 && !draft.spans.length;
    save.disabled = draft.label == null || needsSpan;
    save.title = save.disabled ? "请先点选表情或选择判断" : "保存人工标注，下次重训时生效";
    if (confirm) {
      confirm.disabled = editing;
      confirm.title = editing ? "已有草稿，点还原后可确认原弱标签" :
        "确认原弱标签和全部片段均正确，加入人工修正训练集";
    }
    status.replaceChildren();
    if (needsSpan) status.append("请点选代替攻击用词的表情");
    else if (editing) status.append("未提交");
    if (editing) status.append(reset);
  }
  function change(label, spans) {
    draft = {label, spans};
    drafts.set(id, {revision:item.revision, value:draft});
    paint();
  }
  body.onmouseup = event => {
    if (event.button !== 0) return;
    const range = selectedRange(body);
    if (range) {
      const [a,b] = range;
      const hits = item.symbols.filter(([x,y]) => x < b && y > a);
      if (!hits.length) {
        status.replaceChildren("所选文字中没有可标注的表情");
        if (drafts.has(id)) status.append(reset);
        return;
      }
      const spans = draft.spans.filter(([x,y]) => y <= a || x >= b);
      change(1, [...spans, ...hits].sort((l,r) => l[0]-r[0]));
    } else if (event.target.dataset.span != null && window.getSelection().isCollapsed) {
      change(1, draft.spans.filter((_,i) => i !== Number(event.target.dataset.span)));
    } else if (event.target.dataset.start != null && window.getSelection().isCollapsed) {
      const pair = [Number(event.target.dataset.start), Number(event.target.dataset.end)];
      change(1, [...draft.spans, pair].sort((l,r) => l[0]-r[0]));
    }
  };
  paint();
  return row;
}

export default function({parentElement, data, setTriggerValue}) {
  if (data.saved) {
    for (const id of drafts.keys()) {
      if (id.endsWith("/" + data.saved)) drafts.delete(id);
    }
  }
  const root = parentElement.querySelector(".fn23-posts");
  root.removeAttribute("aria-busy");
  const send = action => {
    if (root.hasAttribute("aria-busy")) return;
    root.setAttribute("aria-busy", "true");
    setTriggerValue("action", action);
  };
  const top = pager(data, send);
  root.replaceChildren(top, ...data.items.map((item,i) => post(item,i,data,send)), pager(data,send));
  if (scrollToList) {
    top.scrollIntoView({block:"start"});
    scrollToList = false;
  }
}
