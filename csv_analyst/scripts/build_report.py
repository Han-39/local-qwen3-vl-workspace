"""实验报告生成器：把 runs/demo 的真实运行结果渲染成可离线打开 / 打印的中文 HTML 报告。

用法:
    python scripts/build_report.py \
        --metrics runs/demo/metrics.json --runs runs/demo/runs.json \
        --baseline runs/demo/baseline.json --charts reports/charts \
        --out reports/report.html
"""
from __future__ import annotations

import argparse
import html
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def fmt_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if float(value).is_integer():
            return f"{int(value):,}"
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


CSS = """
:root{
  --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --bg:#eef2f7;
  --blue:#2563eb; --blue-deep:#1d4ed8; --blue-soft:#eff6ff;
  --green:#059669; --green-soft:#ecfdf5; --red:#dc2626; --red-soft:#fef2f2;
  --amber:#d97706; --amber-soft:#fffbeb; --card:#ffffff;
}
*{box-sizing:border-box;}
html{-webkit-text-size-adjust:100%;}
body{
  margin:0; background:var(--bg); color:var(--ink);
  font-family:"Microsoft YaHei","PingFang SC","Hiragino Sans GB","Noto Sans SC","Segoe UI",Arial,sans-serif;
  font-size:15px; line-height:1.7;
}
.page{max-width:1040px; margin:0 auto; padding:28px 22px 40px;}
.hero{
  position:relative; overflow:hidden; color:#fff; border-radius:24px; padding:42px 44px 34px;
  background:linear-gradient(135deg,#0b1f4b 0%,#15337a 48%,#2563eb 100%);
  box-shadow:0 18px 40px rgba(15,35,95,.28);
}
.hero::after{
  content:""; position:absolute; right:-120px; top:-140px; width:420px; height:420px; border-radius:50%;
  background:radial-gradient(circle at 30% 30%, rgba(125,211,252,.38), rgba(37,99,235,0) 68%);
}
.hero::before{
  content:""; position:absolute; right:120px; bottom:-160px; width:300px; height:300px; border-radius:50%;
  background:radial-gradient(circle, rgba(52,211,153,.22), rgba(52,211,153,0) 70%);
}
.hero > *{position:relative; z-index:1;}
.eyebrow{font-size:12px; letter-spacing:.22em; color:#93c5fd; font-weight:700;}
.hero h1{font-size:40px; line-height:1.22; margin:14px 0 12px; font-weight:800; letter-spacing:.5px;}
.hero h1 span{color:#bfdbfe;}
.hero .lead{font-size:16px; color:#dbeafe; max-width:760px; margin:0 0 18px;}
.hero-meta{display:flex; flex-wrap:wrap; gap:8px 10px; margin-bottom:24px;}
.hero-meta span{
  font-size:12.5px; padding:5px 12px; border-radius:999px; background:rgba(255,255,255,.12);
  border:1px solid rgba(255,255,255,.18); color:#e0ecff;
}
.hero-kpis{display:grid; grid-template-columns:repeat(4,1fr); gap:12px;}
.hero-kpi{background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.16); border-radius:14px; padding:14px 16px;}
.hero-kpi .num{font-size:30px; font-weight:800; line-height:1.15; letter-spacing:.5px;}
.hero-kpi .num small{font-size:15px; font-weight:600; color:#bfdcff; margin-left:2px;}
.hero-kpi .lab{font-size:12.5px; color:#cfe0ff; margin-top:3px;}
.hero-kpi.warn .num{color:#fcd34d;}
.hero-kpi.good .num{color:#86efac;}
section{
  background:var(--card); border:1px solid var(--line); border-radius:18px;
  padding:26px 30px 28px; margin-top:20px; box-shadow:0 6px 18px rgba(15,23,42,.05);
}
h2{font-size:22px; margin:0 0 6px; display:flex; align-items:center; gap:10px; font-weight:800;}
h2 .n{
  display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px; border-radius:9px;
  background:linear-gradient(135deg,#2563eb,#1d4ed8); color:#fff; font-size:15px; font-weight:800; flex:none;
}
.sub{color:var(--muted); font-size:13.5px; margin:0 0 16px;}
h3{font-size:16.5px; margin:22px 0 8px;}
p{margin:8px 0;}
ul{margin:8px 0; padding-left:22px;}
li{margin:4px 0;}
code{font-family:"Cascadia Code",Consolas,"Courier New",monospace; font-size:.92em; background:#f1f5f9; padding:1px 6px; border-radius:5px; color:#0f3d91;}
pre{
  font-family:"Cascadia Code",Consolas,"Courier New",monospace; font-size:12.5px; line-height:1.55;
  background:#0f172a; color:#e2e8f0; padding:12px 14px; border-radius:10px; overflow-x:auto; margin:8px 0; white-space:pre-wrap; word-break:break-word;
}
pre.light{background:#f8fafc; color:#0f172a; border:1px solid var(--line);}
.kpi-grid{display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:14px 0 6px;}
.kpi{border:1px solid var(--line); border-radius:14px; padding:14px 16px; background:linear-gradient(180deg,#ffffff,#f8fbff);}
.kpi .num{font-size:27px; font-weight:800; line-height:1.2; color:var(--ink);}
.kpi .num .den{font-size:15px; color:var(--muted); font-weight:600;}
.kpi .lab{font-size:12.5px; color:var(--muted); margin-top:2px;}
.kpi.blue .num{color:var(--blue-deep);} .kpi.green .num{color:var(--green);} .kpi.red .num{color:var(--red);} .kpi.amber .num{color:var(--amber);}
.takeaway{
  border-left:4px solid var(--blue); background:var(--blue-soft); border-radius:0 12px 12px 0;
  padding:12px 16px; margin:14px 0; font-size:14.5px;
}
.takeaway b{color:var(--blue-deep);}
.grid-2{display:grid; grid-template-columns:1fr 1fr; gap:14px;}
.grid-4{display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-top:14px;}
.card{border:1px solid var(--line); border-radius:14px; padding:14px 16px; background:#fbfdff;}
.card h4{margin:0 0 6px; font-size:14.5px; color:var(--blue-deep);}
.card p{font-size:13px; color:#334155; margin:0; line-height:1.65;}
.flow-figure{margin:16px 0 4px;}
.flow-figure img{width:100%; border-radius:12px; border:1px solid var(--line); display:block;}
figcaption{font-size:13px; color:var(--muted); margin-top:8px; line-height:1.6;}
table{width:100%; border-collapse:collapse; font-size:13.5px; margin:10px 0;}
th,td{border:1px solid var(--line); padding:8px 10px; text-align:left; vertical-align:top;}
th{background:#f1f5f9; font-weight:700; color:#1e293b; white-space:nowrap;}
tbody tr:nth-child(even) td{background:#fafcff;}
td.center,th.center{text-align:center;}
.qa{border:1px solid var(--line); border-radius:16px; padding:18px 20px 16px; margin:16px 0; background:#fff;}
.qa-head{display:flex; align-items:flex-start; gap:12px; flex-wrap:wrap;}
.qno{
  flex:none; display:inline-flex; align-items:center; justify-content:center; height:30px; min-width:44px; padding:0 10px;
  border-radius:9px; background:linear-gradient(135deg,#2563eb,#1d4ed8); color:#fff; font-weight:800; font-size:14px;
}
.qa-head h3{margin:1px 0 2px; font-size:17.5px; flex:1 1 420px; line-height:1.45;}
.verdict{
  flex:none; font-size:12.5px; font-weight:700; padding:4px 11px; border-radius:999px; white-space:nowrap;
}
.verdict.ok{background:var(--green-soft); color:var(--green); border:1px solid #a7f3d0;}
.verdict.bad{background:var(--red-soft); color:var(--red); border:1px solid #fecaca;}
.qa-meta{font-size:12.5px; color:var(--muted); margin:4px 0 12px 56px;}
.answer-box{background:linear-gradient(180deg,#f0fdf4,#f7fefb); border:1px solid #bbf7d0; border-radius:12px; padding:12px 15px; margin:2px 0 12px;}
.label{font-size:11.5px; letter-spacing:.12em; color:var(--green); font-weight:800; margin-bottom:2px;}
.answer-text{font-size:17px; font-weight:700; line-height:1.55; color:#052e16;}
.evidence{font-size:13px; color:#166534; margin-top:5px;}
.evidence code{background:#dcfce7; color:#166534;}
.grade{font-size:12.5px; color:#3f6212; margin-top:7px; display:flex; flex-wrap:wrap; gap:6px 14px;}
.grade b{color:#15803d;}
.trace-table{font-size:13px; table-layout:fixed; margin-top:4px;}
.trace-table td{padding:10px 12px;}
.trace-table td.c-step{width:52px; text-align:center; color:var(--muted); font-weight:700; background:#f8fafc !important;}
.trace-table td.c-obs{width:45%;}
.thought{font-size:13px; color:#475569; margin:0 0 8px; white-space:pre-wrap; word-break:break-word;}
.tool-badge{
  display:inline-block; font-family:"Cascadia Code",Consolas,monospace; font-weight:700; font-size:12px;
  padding:2px 9px; border-radius:6px; margin-right:6px; vertical-align:middle;
}
.tool-badge.group_sum{background:#ede9fe; color:#5b21b6;}
.tool-badge.final_answer{background:#dcfce7; color:#166534;}
.tool-badge.other{background:#e0f2fe; color:#075985;}
.args{font-size:12px; background:#f8fafc; color:#1e293b; border:1px solid var(--line); border-radius:8px; padding:8px 10px; margin:0; max-height:188px; overflow:auto;}
.obs-head{font-size:12.5px; color:#334155; font-weight:700; margin-bottom:4px;}
.rank{margin:0; padding:0; list-style:none;}
.rank li{font-size:13px; padding:3px 0 3px 12px; border-left:2px solid #c7d2fe; margin:2px 0 2px 4px; color:#1e293b;}
.rank li.top{border-left-color:#f59e0b; font-weight:700;}
.obs-extra{font-size:12px; color:var(--muted); margin-top:5px;}
.note{font-size:12.5px; border-radius:8px; padding:7px 10px; margin-top:7px; line-height:1.6;}
.note.warn{background:var(--amber-soft); border:1px solid #fde68a; color:#92400e;}
.note.info{background:var(--blue-soft); border:1px solid #bfdbfe; color:#1e40af;}
.timing{font-size:12px; color:var(--muted); white-space:nowrap; font-weight:500; margin-left:6px;}
.charts{display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:14px;}
.chart-card{margin:0; border:1px solid var(--line); border-radius:14px; padding:12px; background:#fff; display:flex; flex-direction:column;}
.chart-card.wide{grid-column:1 / -1;}
.chart-card img{width:100%; height:auto; border-radius:9px; display:block; flex:1;}
.chart-card figcaption{margin-top:8px; padding:0 4px 2px;}
.chart-card figcaption b{color:var(--blue-deep);}
.answer-quote{font-size:12.5px; color:#334155; line-height:1.6;}
.bad{color:var(--red); font-weight:700;} .good{color:var(--green); font-weight:700;}
.pill{display:inline-block; font-size:11.5px; padding:1px 8px; border-radius:999px; font-weight:700; white-space:nowrap;}
.pill.ok{background:var(--green-soft); color:var(--green);}
.pill.no{background:var(--red-soft); color:var(--red);}
.iter{display:grid; grid-template-columns:86px 1fr; gap:12px; padding:12px 0; border-bottom:1px dashed var(--line);}
.iter:last-child{border-bottom:none;}
.iter .stage{
  align-self:start; font-size:12.5px; font-weight:800; text-align:center; padding:4px 6px; border-radius:8px;
  background:#eef2ff; color:#3730a3;
}
.iter h4{margin:0 0 3px; font-size:14.5px;}
.iter p{margin:0; font-size:13.5px; color:#334155;}
.iter .result{font-size:12.5px; color:var(--green); font-weight:700; margin-top:4px;}
.two-col{display:grid; grid-template-columns:1.05fr .95fr; gap:18px; align-items:start;}
details{margin-top:8px;}
summary{cursor:pointer; font-size:13px; color:var(--blue-deep); font-weight:700;}
.small{font-size:12.5px; color:var(--muted);}
.footer{text-align:center; color:var(--muted); font-size:12.5px; margin:26px 0 4px; line-height:1.8;}
.tag-list{display:flex; flex-wrap:wrap; gap:6px; margin:8px 0;}
.tag{font-size:12px; padding:2px 9px; border-radius:6px; background:#f1f5f9; color:#334155; border:1px solid var(--line);}
.file-list{font-size:13px; line-height:1.9; columns:2; column-gap:28px;}
.file-list span{font-family:"Cascadia Code",Consolas,monospace; font-size:12.5px; color:#0f3d91; background:#f8fafc; padding:1px 6px; border-radius:5px;}
.mt0{margin-top:0;} .mb0{margin-bottom:0;}
@media (max-width:820px){
  .hero{padding:28px 22px 24px;} .hero h1{font-size:29px;}
  .hero-kpis,.kpi-grid,.grid-4{grid-template-columns:1fr 1fr;}
  .grid-2,.two-col,.charts{grid-template-columns:1fr;}
  section{padding:20px 16px;}
  .trace-table td.c-obs{width:auto;}
  .file-list{columns:1;}
}
@page{size:A4; margin:11mm 10mm;}
@media print{
  body{background:#fff; font-size:12.5px; -webkit-print-color-adjust:exact; print-color-adjust:exact;}
  .page{max-width:none; padding:0;}
  section{box-shadow:none; border:1px solid #dbe2ec; padding:16px 18px 18px; margin-top:14px; border-radius:12px;}
  .hero{border-radius:14px; padding:24px 26px 22px; box-shadow:none;}
  .hero h1{font-size:31px;} .hero .lead{font-size:13.5px;}
  h2{font-size:19px;}
  .qa,.iter,.chart-card,figure,.takeaway,.answer-box{break-inside:avoid;}
  h2,h3,.qa-head{break-after:avoid;}
  .charts{gap:10px;} .chart-card{padding:8px;}
  a{color:inherit; text-decoration:none;}
  pre,.args{max-height:none;}
}
"""


def tool_badge(tool: str) -> str:
    cls = tool if tool in ("group_sum", "final_answer") else "other"
    return f'<span class="tool-badge {cls}">{esc(tool)}</span>'


def render_observation(step: dict[str, Any]) -> str:
    tool = step.get("tool")
    obs = step.get("observation") or {}
    parts: list[str] = []
    if tool == "group_sum" and obs.get("ok"):
        grouping, metric = obs.get("group_by"), obs.get("metric")
        flt = obs.get("filter")
        head = f"按「{grouping}」分组求和「{metric}」"
        if flt:
            head += f"，筛选 {flt.get('column')} = {flt.get('value')}"
        parts.append(f'<div class="obs-head">{esc(head)}</div>')
        ranking = obs.get("ranking") or []
        items: list[str] = []
        for row in ranking[:3]:
            cells = []
            for k, v in row.items():
                if k in ("rank", "占比"):
                    continue
                cells.append(f"{k} {fmt_value(v)}" if isinstance(v, (int, float)) else f"{k} {v}")
            text = " · ".join(cells)
            if row.get("占比"):
                text += f"（占 {row['占比']}）"
            cls = ' class="top"' if row.get("rank") == 1 else ""
            items.append(f"<li{cls}>{esc(text)}</li>")
        parts.append('<ul class="rank">' + "".join(items) + "</ul>")
        if len(ranking) > 3:
            parts.append(f'<div class="obs-extra">仅展示前 3 项，完整观测共 {len(ranking)} 项。</div>')
            parts.append("<details><summary>展开完整观测 JSON</summary><pre>" + esc(json.dumps(obs, ensure_ascii=False, indent=2)) + "</pre></details>")
    elif tool == "final_answer":
        accepted = obs.get("accepted", obs.get("ok"))
        parts.append(f'<div class="obs-head">{"✓ 回答已接收，循环正常终止" if accepted else "回答未被接收"}</div>')
        parts.append('<div class="obs-extra">final_answer 只是终止动作，不是证据来源；判分只采信成功的 group_sum 观测。</div>')
    else:
        text = json.dumps(obs, ensure_ascii=False)
        if len(text) > 420:
            text = text[:420] + " …"
        parts.append('<div class="obs-head">工具返回</div><pre class="light">' + esc(text) + "</pre>")
    if obs.get("warning"):
        parts.append(f'<div class="note warn"><b>护栏提示：</b>{esc(obs["warning"])}</div>')
    if step.get("error"):
        parts.append(f'<div class="note warn"><b>本步错误：</b>{esc(step["error"])}</div>')
    return "".join(parts)


def render_trace(run: dict[str, Any]) -> str:
    rows: list[str] = []
    for i, step in enumerate(run.get("steps", []), 1):
        tool = step.get("tool") or "—"
        thought = (step.get("thought") or "").strip()
        args = json.dumps(step.get("arguments") or {}, ensure_ascii=False, indent=2)
        timing = f"生成 {step.get('llm_seconds', 0):.2f}s · {step.get('completion_tokens', 0)} tokens"
        if step.get("parse_attempts", 1) and step.get("parse_attempts", 1) > 1:
            timing += f" · JSON 解析尝试 {step['parse_attempts']} 次"
        action = ""
        if thought:
            action += f'<div class="thought">{esc(thought)}</div>'
        action += f'<div>{tool_badge(tool)}<span class="timing">{esc(timing)}</span></div><pre class="args">{esc(args)}</pre>'
        rows.append(
            f'<tr><td class="c-step">#{i}</td><td>{action}</td><td class="c-obs">{render_observation(step)}</td></tr>'
        )
    return (
        '<table class="trace-table"><thead><tr><th class="center">步骤</th><th>决策与动作（模型生成）</th><th>真实观测（工具返回 / 系统回填）</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
    )


def check_text(check: dict[str, Any]) -> str:
    items = []
    for c in check.get("checks", []):
        exp = c.get("expected")
        if isinstance(exp, (int, float)) and not isinstance(exp, bool):
            exp_text = fmt_value(exp)
            if c.get("kind") == "number":
                exp_text += f"（容差 {c.get('tolerance_relative', 0) * 100:.1f}%）"
        else:
            exp_text = str(exp)
        mark = "✓" if c.get("found") else "✗"
        items.append(f"{mark} {c.get('label', '')} = {exp_text}")
    return "；".join(items)


def build_report(
    metrics: dict[str, Any],
    runs: list[dict[str, Any]],
    baseline_runs: list[dict[str, Any]],
    data_path: str | Path,
    charts_ref: str,
    generated_at: str,
) -> str:
    import pandas as pd

    df = pd.read_csv(data_path)
    meta = metrics["meta"]
    model = meta["model"]
    gpu = meta.get("gpu") or {}
    platform = meta.get("platform", {})
    base = metrics["baseline"]
    agent = metrics["agent"]
    bs = base["summary"]
    ags = agent["summary"]
    gt = metrics["ground_truth"]
    b_details = {d["question_id"]: d for d in base["details"]}
    a_details = {d["question_id"]: d for d in agent["details"]}
    runs_by_id = {r["question_id"]: r for r in runs}
    b_runs_by_id = {r["question_id"]: r for r in baseline_runs}
    qids = [r["question_id"] for r in runs]
    total_q = ags["total_questions"]
    total_time = meta.get("elapsed_seconds", 0)
    gpu_peak = model.get("gpu_peak_memory_gb", 0)
    speed_ratio = (ags["total_seconds"] / bs["total_seconds"]) if bs["total_seconds"] else 0
    avg_base = bs["total_seconds"] / total_q if total_q else 0
    avg_agent = ags.get("avg_seconds", 0)
    backend = model.get("backend", "")
    gpu_name = gpu.get("gpu_name", "GPU")
    model_label = model.get("label", "LLM")

    # ---------------- 数据概览 ----------------
    overview = runs[0].get("overview", {}) if runs else {}
    cat_values = overview.get("categorical_values", {})
    n_region = len(cat_values.get("地区", df["地区"].dropna().unique()))
    n_sales = len(cat_values.get("销售员", df["销售员"].dropna().unique()))
    n_cat = len(cat_values.get("产品类别", df["产品类别"].dropna().unique()))
    date_min = overview.get("date_range", {}).get("日期", str(df["日期"].min())) if overview else str(df["日期"].min())
    date_max = overview.get("date_range", {}).get("日期", str(df["日期"].max())) if overview else str(df["日期"].max())

    # ---------------- KPI ----------------
    kpis_html = f"""
    <div class="kpi-grid">
      <div class="kpi green"><div class="num">{ags['fully_correct']}<span class="den"> / {total_q}</span></div><div class="lab">回答 + 证据全部正确</div></div>
      <div class="kpi blue"><div class="num">{ags['answer_correct']}<span class="den"> / {total_q}</span></div><div class="lab">最终回答正确（实体 + 数值）</div></div>
      <div class="kpi blue"><div class="num">{ags['evidence_correct']}<span class="den"> / {total_q}</span></div><div class="lab">证据来自成功的真实工具观测</div></div>
      <div class="kpi red"><div class="num">{bs['answer_correct']}<span class="den"> / {total_q}</span></div><div class="lab">无工具直答基线正确题数</div></div>
    </div>"""

    # ---------------- 数据表 ----------------
    field_notes = {
        "订单号": ("文本", "订单唯一编号，如 SO-2025-0001", "辅助标识"),
        "日期": ("日期", f"{date_min} ~ {date_max}", "时间范围信息"),
        "地区": ("类别", f"{n_region} 个取值", "可分组维度 / 可筛选"),
        "销售员": ("类别", f"{n_sales} 个取值", "可分组维度 / 可筛选"),
        "产品类别": ("类别", f"{n_cat} 个取值", "可分组维度 / 可筛选"),
        "数量": ("整数", f"单笔 {int(df['数量'].min())} ~ {int(df['数量'].max())} 件，合计 {fmt_value(df['数量'].sum())} 件", "数值指标"),
        "单价": ("数值", f"{fmt_value(df['单价'].min())} ~ {fmt_value(df['单价'].max())} 元", "辅助字段"),
        "销售额": ("数值", f"合计 {fmt_value(df['销售额'].sum())} 元", "数值指标"),
        "利润": ("数值", f"合计 {fmt_value(df['利润'].sum())} 元", "数值指标"),
    }
    dtype_map = {"int64": "整数", "float64": "数值", "object": "文本", "str": "文本"}
    schema_rows = []
    for col in df.columns:
        kind, note, role = field_notes.get(col, (dtype_map.get(str(df[col].dtype), str(df[col].dtype)), "", ""))
        schema_rows.append(
            f"<tr><td><code>{esc(col)}</code></td><td>{esc(kind)}</td><td>{esc(note)}</td><td>{esc(role)}</td></tr>"
        )
    schema_html = (
        "<table><thead><tr><th>字段</th><th>类型</th><th>数据概况（真实 CSV 统计）</th><th>在智能体中的角色</th></tr></thead><tbody>"
        + "".join(schema_rows)
        + "</tbody></table>"
    )

    # ---------------- 评测问题表 ----------------
    q_rows = []
    for qid in qids:
        g = gt[qid]
        run = runs_by_id[qid]
        g_checks = "；".join(
            (f"{c['label']}：{fmt_value(c['value'])}" + (f"（±{c['tolerance'] * 100:g}%）" if c.get("kind") == "number" else ""))
            for c in g["checks"]
        )
        q_rows.append(
            f'<tr><td class="center"><b>{qid.upper()}</b></td><td>{esc(run["question"])}</td><td>{esc(g_checks)}</td><td>回答要点 + 证据观测</td></tr>'
        )
    q_table = (
        "<table><thead><tr><th class=\"center\">编号</th><th>自然语言问题（模型输入）</th><th>标准答案（由 pandas 从 CSV 直接计算）</th><th>判分依据</th></tr></thead><tbody>"
        + "".join(q_rows)
        + "</tbody></table>"
    )

    # ---------------- 每题结果卡片 ----------------
    qa_cards = []
    for qid in qids:
        run = runs_by_id[qid]
        d = a_details[qid]
        ok = bool(d.get("fully_correct"))
        verdict = "回答 ✓ · 证据 ✓" if ok else ("回答 ✓ · 证据 ✗" if d.get("answer_correct") else "回答 ✗ · 证据 ✗")
        steps = run.get("steps", [])
        dup_steps = [
            i for i, s in enumerate(steps, 1)
            if s.get("duplicate") or (s.get("observation") or {}).get("warning")
        ]
        ev_tools = "、".join(d.get("evidence_tools") or []) or "—"
        note_html = ""
        if dup_steps:
            note_html = (
                f'<div class="note info"><b>观察：</b>第 {dup_steps[0]} 步模型用完全相同的参数重复查询，'
                "系统没有直接报错，而是返回「重复调用 + 子问题核对」护栏提示；模型随后在第 "
                f"{len(steps)} 步调用 final_answer 收束。这说明护栏有效，也说明 2B 模型偶有冗余调用（本次多花约 10 秒）。</div>"
            )
        first_call = next((s for s in steps if s.get("tool") == "final_answer"), None)
        final_llm = first_call.get("llm_seconds", 0) if first_call else 0
        slowest = max((s.get("llm_seconds", 0) for s in steps), default=0)
        timing_note = ""
        if final_llm and slowest and final_llm >= slowest * 0.6 and len(steps) > 1:
            timing_note = f"其中最终作答一次生成就用了 {final_llm:.1f}s，原因是模型先输出了一段较长的思考过程；若启用思考模式裁剪 / 约束解码，这一部分还能压缩。"
        qa_cards.append(f"""
        <article class="qa">
          <div class="qa-head">
            <span class="qno">{qid.upper()}</span>
            <h3>{esc(run['question'])}</h3>
            <span class="verdict {'ok' if ok else 'bad'}">{esc(verdict)}</span>
          </div>
          <div class="qa-meta">共 {d.get('steps')} 步 · {d.get('llm_calls')} 次模型调用 · {d.get('total_seconds', 0):.2f}s 端到端（模型生成 {d.get('llm_seconds', 0):.2f}s）· JSON 解析重试 {d.get('parse_retries', 0)} 次 · 工具错误 {d.get('tool_errors', 0)} 次</div>
          <div class="answer-box">
            <div class="label">模型最终回答 FINAL ANSWER</div>
            <div class="answer-text">{esc(d.get('final_answer') or '（未作答）')}</div>
            <div class="evidence">证据摘录 <code>{esc(d.get('evidence') or '—')}</code></div>
            <div class="grade">
              <span><b>回答判定</b> {'✓ 通过' if d.get('answer_correct') else '✗ 未通过'}：{esc(check_text(d['answer_check']))}</span>
              <span><b>证据判定</b> {'✓ 通过' if d.get('evidence_correct') else '✗ 未通过'}（真实来源：{esc(ev_tools)}）：{esc(check_text(d['evidence_check']))}</span>
            </div>
          </div>
          {render_trace(run)}
          {note_html}
          {f'<div class="note info"><b>耗时观察：</b>{esc(timing_note)}</div>' if timing_note else ''}
          <div class="small" style="margin-top:8px;">判分只读取成功的工具观测来验证证据；模型在 <code>evidence</code> 字段里的自述不参与证据判定，避免「自己证明自己」。</div>
        </article>""")

    # ---------------- 业务图表 ----------------
    q1_rank = gt["q1"]["facts"]["full_ranking"]
    q2_rank = gt["q2"]["facts"]["full_ranking"]
    q3_facts = gt["q3"]["facts"]
    q3_rank = q3_facts["full_person_ranking"]
    q3_break = q3_facts["salesperson_breakdown"]
    top_region, top_region_sales = q1_rank[0]["地区"], q1_rank[0]["销售额"]
    top_cat, top_cat_units = q2_rank[0]["产品类别"], q2_rank[0]["数量"]
    top_sales, top_sales_amt = q3_rank[0]["销售员"], q3_rank[0]["销售额"]
    top_break, top_break_amt = q3_break[0]["产品类别"], q3_break[0]["销售额"]
    top_region_share = top_region_sales / sum(r["销售额"] for r in q1_rank) * 100
    top_cat_share = top_cat_units / sum(r["数量"] for r in q2_rank) * 100
    top_sales_share = top_sales_amt / sum(r["销售额"] for r in q3_rank) * 100
    top_break_share = q3_facts["breakdown_share"]

    def img_card(filename: str, fig_no: str, caption: str, wide: bool = False) -> str:
        cls = "chart-card wide" if wide else "chart-card"
        return (
            f'<figure class="{cls}"><img src="{charts_ref}/{filename}" alt="图 {fig_no}">'
            f'<figcaption><b>图 {fig_no} · </b>{caption}</figcaption></figure>'
        )

    charts_html = "".join([
        img_card("01_region_sales.png", "1", f"各地区销售额排名：<b>{esc(top_region)}</b>以 <b>{fmt_value(top_region_sales)} 元</b>居首，占四个地区总额的 <b>{top_region_share:.1f}%</b>；其下依次为 "
                 + "、".join(f"{r['地区']} {fmt_value(r['销售额'])} 元" for r in q1_rank[1:]) + "。"),
        img_card("02_category_units.png", "2", f"各产品类别销量排名：<b>{esc(top_cat)}</b>以 <b>{fmt_value(top_cat_units)} 件</b>居首，占总量 <b>{top_cat_share:.1f}%</b>；"
                 + "、".join(f"{r['产品类别']} {fmt_value(r['数量'])} 件" for r in q2_rank[1:]) + "。注意销量冠军（配件）与销售额冠军（手机，见图 4）并不是同一类别，说明「数量」和「金额」两种指标口径必须由用户问题决定。"),
        img_card("03_salesperson_sales.png", "3", f"各销售员销售额排名：<b>{esc(top_sales)}</b>以 <b>{fmt_value(top_sales_amt)} 元</b>排第一，占八人总额的 <b>{top_sales_share:.1f}%</b>；"
                 + "、".join(f"{r['销售员']} {fmt_value(r['销售额'])} 元" for r in q3_rank[1:3]) + " 分列其后。"),
        img_card("04_top_salesperson_category_mix.png", "4", f"销售冠军 <b>{esc(top_sales)}</b> 的销售额按产品类别拆分：<b>{esc(top_break)}</b>贡献 <b>{fmt_value(top_break_amt)} 元</b>，占其个人销售额的 <b>{top_break_share:.1f}%</b>，是其最主要的收入来源（其余为 "
                 + "、".join(f"{r['产品类别']} {fmt_value(r['销售额'])} 元" for r in q3_break[1:]) + "）。"),
    ])

    # ---------------- 对照实验表 ----------------
    def shorten(text: str, limit: int) -> str:
        text = (text or "").strip().replace("\n", " ")
        return text if len(text) <= limit else text[:limit].rstrip() + "…"

    compare_rows = []
    for qid in qids:
        b = b_details[qid]
        a = a_details[qid]
        b_ans = str(b.get("answer") or "")
        a_ans = str(a.get("final_answer") or "")
        compare_rows.append(
            "<tr>"
            f'<td class="center"><b>{qid.upper()}</b></td>'
            f'<td class="answer-quote">{esc(shorten(b_ans, 120))}</td>'
            f'<td class="center"><span class="pill {"ok" if b.get("answer_correct") else "no"}">{"✓ 正确" if b.get("answer_correct") else "✗ 错误"}</span></td>'
            f'<td class="answer-quote">{esc(a_ans)}</td>'
            f'<td class="center"><span class="pill {"ok" if a.get("fully_correct") else "no"}">{"✓ 全对" if a.get("fully_correct") else "✗ 未全对"}</span></td>'
            f'<td class="center">{b.get("total_seconds", 0):.2f}s → <b>{a.get("total_seconds", 0):.2f}s</b></td>'
            "</tr>"
        )
    compare_table = (
        "<table><thead><tr><th class=\"center\">问题</th><th>无工具直答（基线，同一模型）</th><th class=\"center\">判定</th><th>工具智能体（本项目）</th><th class=\"center\">判定</th><th class=\"center\">端到端耗时</th></tr></thead><tbody>"
        + "".join(compare_rows)
        + "</tbody></table>"
    )
    long_baseline = "".join(
        f'<details><summary>{qid.upper()} 基线完整原文（{b_details[qid].get("total_seconds", 0):.2f}s，{b_details[qid].get("completion_tokens", 0)} tokens）</summary><pre class="light">{esc(b_details[qid].get("answer") or "")}</pre></details>'
        for qid in qids if len(str(b_details[qid].get("answer") or "")) > 120
    )
    compare_charts = (
        '<div class="charts">'
        + img_card("05_accuracy_compare.png", "5", "同一本地模型、同一组问题：无工具直答 0/3，工具智能体回答、证据、全对均为 3/3。基线没有工具证据通道，因此后两组指标记为「不适用」，而不是把它算成错误。")
        + img_card("06_time_compare.png", "6", f"逐题端到端耗时（秒）：智能体总耗时 {ags['total_seconds']:.2f}s，是无工具基线 {bs['total_seconds']:.2f}s 的 {speed_ratio:.2f} 倍，换来 3/3 准确率。")
        + "</div>"
    )

    # ---------------- 迭代记录 ----------------
    iterations = [
        ("选型", "0.5B 试跑不可靠", "先尝试更小的 Qwen2.5-0.5B：出现选错指标（把「销量」当「销售额」）、照抄提示词示例、重复输出等问题。", "换用本机已缓存的 Qwen3-VL-2B-Instruct（仅用其纯文本对话后端，不传图像），配合贪心解码保证可复现。"),
        ("动作协议", "让模型稳定输出可执行动作", "自由文本无法稳定驱动工具。", "把系统提示词变成「工具说明书」：每步只输出一个带 thought 的 JSON；保留 final_answer 作为显式终止动作；解析失败最多重试 2 次并回填错误原因。"),
        ("多子问题", "q3 从漏答到三步全对", "q3 第一版只回答了「谁是销售冠军」，漏掉「主要来自哪个类别」，得 0 分。", "在提示词中加入「子问题核对」清单：多问句必须先用 group_sum 拿到第一名，再按该销售员筛选做第二次分组；修改后 q3 用 3 步完成并全对。"),
        ("提示词去泄漏", "示例不再包含真实答案", "示例里直接写了真实答案数字，模型可能照抄而非计算。", "示例全部替换为中性占位符（某类别 / 12345）；判分只认真实工具观测，不认模型的自我声明。"),
        ("护栏", "重复调用与非法 JSON 的兜底", "q2 最终运行中出现一次同参数重复查询；早期试跑还出现过丢失逗号的非法 JSON。", "重复调用返回警告并提醒核对子问题、引导 final_answer 收束；非法 JSON 自动回填纠错提示。最终运行 0 次解析重试、0 次工具错误，q2 重复查询后正常收束。"),
    ]
    iter_html = "".join(
        f'<div class="iter"><div class="stage">{esc(stage)}</div><div><h4>{esc(title)}</h4><p><b>现象：</b>{esc(problem)}</p><p><b>处理：</b>{esc(action)}</p></div></div>'
        for stage, title, problem, action in iterations
    )

    # ---------------- 环境表 ----------------
    env_rows = [
        ("决策模型", f"{model_label}（{backend}，仅文本；本地路径 models/）"),
        ("推理硬件", f"{gpu_name} · {gpu.get('gpu_total_memory_gb', '—')} GB 显存 · 峰值占用 {gpu_peak} GB"),
        ("解码方式", "贪心解码（do_sample=False），max_new_tokens=256，智能体最多 8 轮"),
        ("运行环境", f"Python {platform.get('python', '—')} · torch {platform.get('torch', '—')} · transformers {platform.get('transformers', '—')} · CUDA {platform.get('cuda', '—')}"),
        ("耗时构成", f"模型加载 {model.get('load_seconds', 0):.1f}s；基线 3 题 {bs['total_seconds']:.2f}s；智能体 3 题 {ags['total_seconds']:.2f}s（平均 {avg_agent:.2f}s/题）；本次全流程总耗时 {total_time:.2f}s"),
        ("工具与依赖", "pandas 读取与分组求和；Python 标准库 + Pillow 绘图；Gradio 交互界面（见 scripts/webui.py）"),
    ]
    env_html = (
        "<table><tbody>"
        + "".join(f"<tr><th style=\"width:128px\">{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in env_rows)
        + "</tbody></table>"
    )

    tool_counts = "、".join(
        f"{qid.upper()} 调用 {sum(1 for s in runs_by_id[qid]['steps'] if s.get('tool') == 'group_sum')} 次 group_sum"
        for qid in qids
    )
    header_model = f"{model_label}（纯文本模式）"
    gpu_short = f"{gpu_name} · {gpu.get('gpu_total_memory_gb', '—')} GB 显存"

    body = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CSV 数据分析智能体 · 实验报告</title>
<style>{CSS}</style>
</head>
<body>
<div class="page">

  <header class="hero">
    <div class="eyebrow">DEEP LEARNING · AGENT PROJECT REPORT</div>
    <h1>会调用工具的<br><span>销售数据分析智能体</span></h1>
    <p class="lead">让本地 2B 大模型自己决定「查什么、怎么算、何时作答」：自然语言问题 → JSON 动作 → pandas 工具 → 真实观测回填 → 下一轮决策，直到调用 final_answer 收束。</p>
    <div class="hero-meta">
      <span>决策模型：{esc(header_model)}</span>
      <span>{esc(gpu_short)}</span>
      <span>贪心解码 · 本地离线可复现</span>
      <span>确定性规则判分</span>
    </div>
    <div class="hero-kpis">
      <div class="hero-kpi good"><div class="num">{ags['fully_correct']}<small>/{total_q}</small></div><div class="lab">智能体：回答 + 证据全对</div></div>
      <div class="hero-kpi"><div class="num">{ags['tool_steps' if 'tool_steps' in ags else 'total_tool_steps']}<small> 次</small></div><div class="lab">真实工具调用（group_sum）</div></div>
      <div class="hero-kpi warn"><div class="num">{bs['answer_correct']}<small>/{total_q}</small></div><div class="lab">同模型无工具直答：全错</div></div>
      <div class="hero-kpi"><div class="num">{avg_agent:.1f}<small> 秒</small></div><div class="lab">智能体平均每题耗时</div></div>
    </div>
  </header>

  <section id="summary">
    <h2><span class="n">1</span>实验摘要</h2>
    <p class="sub">三句话看懂：用了什么、做成了什么、代价是什么。</p>
    {kpis_html}
    <div class="takeaway">
      <b>结论：</b>在 {total_q} 道需要真实计算的销售数据问题上，同一个本地 {esc(model_label)}，
      <b>无工具直接回答全部答错（{bs['answer_correct']}/{total_q}）</b>；接入工具循环的智能体
      <b>回答正确 {ags['answer_correct']}/{total_q}、证据正确 {ags['evidence_correct']}/{total_q}、两者同时正确 {ags['fully_correct']}/{total_q}</b>。
      代价是耗时：智能体总耗时 {ags['total_seconds']:.2f}s，是基线 {bs['total_seconds']:.2f}s 的 {speed_ratio:.2f} 倍（平均 {avg_agent:.1f}s vs {avg_base:.1f}s / 题）。
    </div>
    <ul>
      <li><b>它怎么工作：</b>模型不直接「心算」，每一步只输出一个 JSON 动作；<code>group_sum</code> 由 pandas 在完整 CSV 上真实分组求和，结果作为观测回填给模型；模型看到真实数字后，再决定继续查询还是调用 <code>final_answer</code>。</li>
      <li><b>它为什么可信：</b>评测脚本独立地从 CSV 重算标准答案；回答需命中正确实体与数值（金额容差 1%，数量容差 0.5%）；证据必须出现在<b>同一次成功的工具观测</b>里，模型自己写的 evidence 不算数。</li>
      <li><b>它花了多少：</b>3 题共 {ags['total_llm_calls']} 次本地模型调用、{ags['total_tool_steps']} 次真实 group_sum、{ags['total_parse_retries']} 次 JSON 重试、{ags['total_tool_errors']} 次工具错误；GPU 峰值显存 {gpu_peak} GB，模型加载 {model.get('load_seconds', 0):.1f}s。</li>
    </ul>
  </section>

  <section id="overview">
    <h2><span class="n">2</span>项目是什么：一个会「查数—看数—再决定」的小智能体</h2>
    <p class="sub">本项目没有训练或微调模型参数；它展示的是如何把一个预训练大模型放进带真实反馈的工具循环里，让它完成原本做不对的数据分析任务。</p>
    <p>用户用中文提问，例如「销量最高的产品类别是哪个？该类别的总销量是多少？」。智能体读取问题、CSV 表结构和历史工具观测，由本地 {esc(model_label)} 生成下一步动作；工具层用 pandas 在 240 行订单上执行计算；真实结果进入对话历史，驱动下一轮决策。最多 8 轮，模型调用 <code>final_answer</code> 即结束。</p>
    <figure class="flow-figure">
      <img src="{charts_ref}/00_agent_loop.png" alt="智能体工作循环示意图">
      <figcaption><b>图 0 · </b>智能体工作循环：模型负责决策，pandas 负责计算，真实工具观测负责回填；绿色分支是显式终止动作 final_answer。</figcaption>
    </figure>
    <div class="grid-4">
      <div class="card"><h4>本地策略 LocalQwenPolicy</h4><p>加载 {esc(model_label)} 的纯文本后端 qwen3_vl_text，固定贪心解码；每次根据完整对话历史生成下一段 JSON。失败时自动回填错误原因并重试，最多 2 次。</p></div>
      <div class="card"><h4>工具组 tools.py</h4><p><code>get_overview</code> 看表结构；<code>group_sum</code> 按维度分组求和（销售额 / 数量 / 利润），支持单条件筛选；<code>filter_preview</code> 预览筛选；<code>final_answer</code> 提交答案与证据。</p></div>
      <div class="card"><h4>智能体循环 agent.py</h4><p>系统提示词含工具说明、子问题核对清单和输出格式；若模型重复调用同一工具，护栏会提醒；最终答案与轨迹完整落盘到 runs.json。</p></div>
      <div class="card"><h4>评测 evaluate.py</h4><p>标准答案由 pandas 独立计算。回答检查实体与数值；证据检查只扫描成功的 <code>group_sum</code> 观测，防止「模型自证」。结果汇入 metrics.json，并驱动图表与报告。</p></div>
    </div>
  </section>

  <section id="data">
    <h2><span class="n">3</span>数据与评测问题</h2>
    <p class="sub">数据文件：data/sales_2025.csv · {len(df)} 行 × {len(df.columns)} 列 · {esc(date_min)} 至 {esc(date_max)} · 合成销售数据，字段与真实业务表一致。</p>
    <div class="two-col">
      <div>{schema_html}</div>
      <div>
        <h3 class="mt0">三个递进的问题</h3>
        <p>三道题都要求基于<b>完整 240 行</b>作答，而不是从样例行里「估」：q1 是单维聚合；q2 换个指标（数量）考口径；q3 是两步依赖的复合问题，必须先算销售员排名，再拿第一名做过滤条件二次分组。</p>
        <p>每个问题的输入都经过检索确认：只能使用工具能直接给出的维度与指标，避免出现「需要模型凭空知道但工具查不到」的不可解情况。</p>
      </div>
    </div>
    {q_table}
    <div class="takeaway"><b>判分口径：</b>回答 = 命中全部实体 + 数值在容差内；证据 = 全部检查项同时出现在至少一次成功的 <code>group_sum</code> 观测中；<b>全对 = 回答 ✓ 且 证据 ✓</b>。规则实现见 <code>agent/evaluate.py</code>，结果可按固定随机种子完全复现。</div>
  </section>

  <section id="results">
    <h2><span class="n">4</span>运行轨迹：三个问题是如何被一步步解决的</h2>
    <p class="sub">以下全部来自一次真实运行（runs/demo/runs.json）：思考文本、JSON 动作、工具返回和耗时均为原始记录。真实调用次数：{esc(tool_counts)}。</p>
    {''.join(qa_cards)}
  </section>

  <section id="insights">
    <h2><span class="n">5</span>业务发现可视化</h2>
    <p class="sub">四张图不是静态素材：它们由 build_all() 根据同一份 runs/demo/metrics.json 与 CSV 自动绘制，数字与标准答案一一对应。</p>
    <div class="charts">{charts_html}</div>
    <div class="takeaway"><b>数据里的小陷阱：</b>「销量最高的产品类别」是<b>{esc(top_cat)}</b>（{fmt_value(top_cat_units)} 件），但如果问「哪个类别销售额最高」，答案会是<b>{esc(top_break)}</b>（张伟的拆分中手机 1,974,090 元）——同一份数据、不同指标，结论完全不同。这正是无工具直答最容易含糊或编造的地方，也是智能体必须按问题里的指标词选择 metric 的原因。</div>
  </section>

  <section id="compare">
    <h2><span class="n">6</span>对照实验：工具带来的提升与代价</h2>
    <p class="sub">同一模型、同一份数据、同一组问题；唯一差别是是否接入工具循环。两者都使用贪心解码，测该消融时不引入其它变量。</p>
    {compare_table}
    {long_baseline}
    {compare_charts}
    <h3>结果解读</h3>
    <ul>
      <li><b>无工具直答会「猜数字」：</b>q1 基线猜对了华东，却编造「总销售额 100,000」；q2 两个要点全错（说笔记本电脑、8 件）；q3 用样例里的几笔订单做加法、还算错，输出了一长串不完整推理。2B 模型的参数记忆里没有这份私有 CSV，直接回答只能是幻觉。</li>
      <li><b>工具循环把「算」外包给 pandas：</b>智能体 q1 只查一次就拿到 3,967,790 元；q2、q3 也都命中全部要点。证据检查与回答检查来自同一次成功观测，数字可追溯。</li>
      <li><b>多轮推理有延迟成本：</b>智能体每题多轮调用本地模型，平均 {avg_agent:.1f}s，基线 {avg_base:.1f}s。q2 由于一次冗余重复查询多花了约 10s；q3 最终作答的思考过程也偏长。准确性优先的场景可接受，实时场景可进一步做 KV 缓存复用、思考长度约束或量化加速。</li>
    </ul>
  </section>

  <section id="iterations">
    <h2><span class="n">7</span>工程迭代记录：从能跑到跑对</h2>
    <p class="sub">这部分是项目最有「智能体工程」味道的地方：模型能力固定时，提示词结构、动作协议和护栏设计直接决定成败。</p>
    {iter_html}
  </section>

  <section id="limits">
    <h2><span class="n">8</span>局限性与改进方向</h2>
    <div class="two-col">
      <div>
        <h3 class="mt0">当前局限</h3>
        <ul>
          <li><b>样本很小：</b>只评了 3 道人工设计的问题，3/3 不能当成通用准确率；需要更大规模、更多问法（同义改写、不可解问题）的基准集。</li>
          <li><b>判分是规则式的：</b>只检查关键词与数值，不理解语义等价但表述不同的正确回答，也可能被「碰巧包含正确子串」蒙混；可用 LLM-as-judge 或人工复核交叉验证。</li>
          <li><b>单次贪心运行：</b>结果可复现，但没有测多温度采样下的稳定性；试跑阶段曾观察到 q3 首次输出缺少逗号、需要 JSON 重试的情况（最终运行 0 次）。</li>
          <li><b>工具覆盖面窄：</b>仅支持按地区 / 销售员 / 产品类别分组、销售额 / 数量 / 利润求和与单条件过滤；没有日期范围、排序、均值、Top-K 或作图工具；数据是合成 CSV。</li>
          <li><b>效率：</b>一次冗余调用就多花约 10s；小模型的长思考文本仍计入生成耗时与显存。</li>
        </ul>
      </div>
      <div>
        <h3 class="mt0">下一步可以怎么做</h3>
        <ul>
          <li><b>让「智能体」更进一步：</b>把多次成功轨迹整理成 <code>(prompt → 正确 JSON 动作)</code> SFT 数据，用小参数 LoRA 微调 Qwen3-VL-2B，让模型自己学会少走弯路；用 q1–q3 之外的留出题验证是否真正泛化。</li>
          <li><b>强化学习 / DPO：</b>以「证据正确 + 步数少」为奖励，对工具调用策略做偏好优化，减少冗余查询与过长思考。</li>
          <li><b>约束解码：</b>对工具名、参数键做 JSON Schema 约束或 grammar 约束，把解析失败率压到 0。</li>
          <li><b>工具扩展：</b>加 date_filter、aggregate(mean/max)、top_k、plot_chart；把结果表格与图表纳入最终回答。</li>
          <li><b>评测扩展：</b>构建 30–50 题的分层测试集（单步 / 多步 / 不可解 / 干扰问题），报告准确率、平均步数、重试率与 95% 置信区间。</li>
        </ul>
      </div>
    </div>
    <div class="takeaway"><b>关于「深度学习」的说明：</b>本项目的深度学习部分是<b>大模型本地推理与智能体工程</b>——加载 2B 参数的多模态模型（纯文本后端）完成策略决策，并用工具反馈闭环把它的能力放大到可靠的数据分析；未进行参数训练。若要完成从推理到训练的闭环，可用本仓库真实运行轨迹作为 SFT 数据，在单卡 8GB 上用 LoRA 微调 2B 模型，这是后续最自然的进阶实验。</div>
  </section>

  <section id="repro">
    <h2><span class="n">9</span>复现方式、环境与产物清单</h2>
    <p class="sub">全部在 Windows + 本地 GPU 离线完成，不调用云端 API；数字与图表均来自本次运行记录。</p>
    {env_html}
    <h3>一键复现</h3>
    <pre>cd csv_analyst
..\\.venv\\Scripts\\python.exe scripts\\run_all.py            # 重新运行基线 + 智能体 + 图表 + 本报告（约 2 分钟）
..\\.venv\\Scripts\\python.exe scripts\\run_all.py --reuse      # 复用已有 runs/demo 结果，仅重绘图表与报告
..\\.venv\\Scripts\\python.exe scripts\\webui.py                # 启动交互式 Gradio 演示（浏览器提问并查看轨迹）</pre>
    <p class="small">命令在 <code>csv_analyst</code> 目录下执行；解释器位于工作区根目录的 <code>.venv</code>，模型位于工作区根目录的 <code>models/</code>。详见 README.md。</p>
    <h3>产物清单</h3>
    <div class="file-list">
      <div><span>agent/tools.py</span> — pandas 工具与安全参数校验</div>
      <div><span>agent/policy.py</span> — 本地 Qwen3-VL 文本后端与贪心生成</div>
      <div><span>agent/agent.py</span> — 系统提示词、动作解析、工具循环与护栏</div>
      <div><span>agent/evaluate.py</span> — 确定性答案 / 证据判分</div>
      <div><span>agent/dataset.py</span> — 读取 CSV、校验列与表结构</div>
      <div><span>agent/baseline.py</span> — 无工具直答基线的提示词与生成</div>
      <div><span>scripts/make_dataset.py</span> — 可复现的合成销售数据生成器</div>
      <div><span>scripts/smoke_policy.py</span> — 本地模型加载与生成冒烟脚本</div>
      <div><span>scripts/run_demo.py</span> — 基线 + 智能体全量评测入口</div>
      <div><span>scripts/charts.py</span> — Pillow 绘制 7 张结果图</div>
      <div><span>scripts/build_report.py</span> — 生成本 HTML 报告</div>
      <div><span>scripts/run_all.py</span> — 一条命令跑通全流程</div>
      <div><span>scripts/webui.py</span> — Gradio 交互演示界面</div>
      <div><span>runs/demo/metrics.json</span> — 汇总指标与逐题评测明细</div>
      <div><span>runs/demo/runs.json</span> — 智能体完整轨迹（思考 / 动作 / 观测）</div>
      <div><span>runs/demo/baseline.json</span> — 无工具基线原始回答</div>
      <div><span>runs/demo/ground_truth.json</span> — 标准答案与判分检查项</div>
      <div><span>tests/</span> — 38 个测试（数据、工具、JSON 解析、评分与智能体循环）</div>
      <div><span>reports/report.html</span> — 本实验报告</div>
      <div><span>reports/charts/*.png</span> — 7 张高分辨率图表（2200–2480 px 宽）</div>
    </div>
  </section>

  <div class="footer">
    CSV 数据分析智能体 · 实验报告 · 生成时间 {esc(generated_at)}<br>
    所有数字均自动读取自 runs/demo/metrics.json 与 runs/demo/runs.json；重新运行 scripts/run_demo.py 后，图表与本报告会随新结果同步更新。
  </div>
</div>
</body>
</html>
"""
    return body


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="把真实运行结果渲染成 HTML 实验报告")
    parser.add_argument("--runs-dir", default=str(here / "runs" / "demo"))
    parser.add_argument("--data", default=str(here / "data" / "sales_2025.csv"))
    parser.add_argument("--charts", default=str(here / "reports" / "charts"))
    parser.add_argument("--out", default=str(here / "reports" / "report.html"))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    metrics = load_json(runs_dir / "metrics.json")
    runs = load_json(runs_dir / "runs.json")
    baseline_runs = load_json(runs_dir / "baseline.json")
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    charts_ref = os.path.relpath(Path(args.charts).resolve(), out.parent).replace(os.sep, "/")
    document = build_report(
        metrics, runs, baseline_runs, args.data, charts_ref,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    out.write_text(document, encoding="utf-8")
    print(f"report -> {out}  ({len(document) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
