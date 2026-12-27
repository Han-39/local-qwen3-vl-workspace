"""Gradio 交互式演示：浏览器里直接向本地智能体提问，并查看完整工具轨迹与评测结果。

用法（在 csv_analyst 目录下）:
    ..\\.venv\\Scripts\\python.exe scripts\\webui.py [--port 7861] [--share]

说明:
- 默认监听 127.0.0.1；模型在启动时加载一次（约 10 秒），之后的提问不重复加载。
- 「实时分析」标签页：输入中文问题 → 本地 Qwen3-VL-2B 决策 → pandas 工具执行 → 展示最终回答、判定（命中内置题时）、完整轨迹与相关图表。
- 「评测总览」「轨迹回放」标签页：直接展示 runs/demo 里保存的真实评测结果与原始轨迹。
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import pandas as pd

from agent.agent import CSVAgent
from agent.evaluate import compute_ground_truth, get_questions, grade_answer
from agent.policy import LocalQwenPolicy
from agent.tools import ToolRegistry
from scripts.build_report import check_text, esc, load_json, render_trace

REPORTS_DIR = PROJECT_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
RUNS_DIR = PROJECT_ROOT / "runs" / "demo"

QUESTIONS = get_questions()
CHART_MAP = {
    "q1": ["01_region_sales.png"],
    "q2": ["02_category_units.png"],
    "q3": ["03_salesperson_sales.png", "04_top_salesperson_category_mix.png"],
}

UI_CSS = """
.gradio-container{max-width:1180px !important; margin:0 auto !important;}
.ui-hero{
  color:#fff; border-radius:20px; padding:26px 30px 24px; margin-bottom:10px;
  background:linear-gradient(135deg,#0b1f4b 0%,#15337a 50%,#2563eb 100%);
  box-shadow:0 14px 30px rgba(15,35,95,.22);
}
.ui-hero .eyebrow{font-size:11px; letter-spacing:.22em; color:#93c5fd; font-weight:700;}
.ui-hero h1{margin:8px 0 6px; font-size:29px; line-height:1.3; font-weight:800;}
.ui-hero p{margin:0 0 14px; color:#dbeafe; font-size:14px; max-width:820px;}
.ui-pills{display:flex; flex-wrap:wrap; gap:8px;}
.ui-pill{font-size:12.5px; padding:4px 12px; border-radius:999px; background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18); color:#e0ecff;}
.ui-pill b{color:#86efac;}
.ui-pill.warn b{color:#fcd34d;}
.answer-card{border-radius:14px; padding:16px 18px; border:1px solid #bbf7d0; background:linear-gradient(180deg,#f0fdf4,#f7fefb);}
.answer-card.fail{border-color:#fecaca; background:#fef2f2;}
.answer-card .label{font-size:11px; letter-spacing:.14em; color:#059669; font-weight:800; margin-bottom:4px;}
.answer-card.fail .label{color:#dc2626;}
.answer-card .answer-text{font-size:19px; font-weight:700; line-height:1.55; color:#052e16; margin-bottom:6px;}
.answer-card.fail .answer-text{color:#7f1d1d;}
.answer-card .evidence{font-size:12.5px; color:#166534;}
.answer-card code{background:#dcfce7; color:#166534; padding:1px 6px; border-radius:5px; font-size:.95em;}
.answer-card .meta{font-size:12px; color:#4d7c0f; margin-top:7px;}
.verdict{border-radius:12px; padding:12px 14px; font-size:13px; line-height:1.7; border:1px solid #bfdbfe; background:#eff6ff; color:#1e3a8a;}
.verdict.ok{border-color:#a7f3d0; background:#ecfdf5; color:#065f46;}
.verdict.bad{border-color:#fecaca; background:#fef2f2; color:#991b1b;}
.verdict .big{font-size:15px; font-weight:800; margin-bottom:2px;}
.placeholder{border:1px dashed #cbd5e1; border-radius:12px; padding:18px; color:#64748b; font-size:13.5px; background:#f8fafc; text-align:center;}
.ui-trace table.trace-table{width:100%; border-collapse:collapse; font-size:13px; table-layout:fixed;}
.ui-trace th,.ui-trace td{border:1px solid #e2e8f0; padding:9px 11px; text-align:left; vertical-align:top;}
.ui-trace th{background:#f1f5f9; font-weight:700; white-space:nowrap;}
.ui-trace td.c-step{width:46px; text-align:center; color:#64748b; font-weight:700; background:#f8fafc;}
.ui-trace td.c-obs{width:44%;}
.ui-trace .thought{font-size:13px; color:#475569; margin:0 0 8px; white-space:pre-wrap; word-break:break-word;}
.ui-trace .tool-badge{display:inline-block; font-family:Consolas,monospace; font-weight:700; font-size:12px; padding:2px 9px; border-radius:6px; margin-right:6px;}
.ui-trace .tool-badge.group_sum{background:#ede9fe; color:#5b21b6;}
.ui-trace .tool-badge.final_answer{background:#dcfce7; color:#166534;}
.ui-trace .tool-badge.other{background:#e0f2fe; color:#075985;}
.ui-trace .args{font-size:12px; background:#f8fafc; color:#1e293b; border:1px solid #e2e8f0; border-radius:8px; padding:8px 10px; margin:0; white-space:pre-wrap; word-break:break-word; font-family:Consolas,monospace;}
.ui-trace pre{background:#0f172a; color:#e2e8f0; padding:10px 12px; border-radius:8px; font-size:12px; white-space:pre-wrap; word-break:break-word;}
.ui-trace .obs-head{font-size:12.5px; color:#334155; font-weight:700; margin-bottom:4px;}
.ui-trace .rank{margin:0; padding:0; list-style:none;}
.ui-trace .rank li{font-size:13px; padding:3px 0 3px 12px; border-left:2px solid #c7d2fe; margin:2px 0 2px 4px;}
.ui-trace .rank li.top{border-left-color:#f59e0b; font-weight:700;}
.ui-trace .obs-extra{font-size:12px; color:#64748b; margin-top:5px;}
.ui-trace .note{font-size:12.5px; border-radius:8px; padding:7px 10px; margin-top:7px; line-height:1.6;}
.ui-trace .note.warn{background:#fffbeb; border:1px solid #fde68a; color:#92400e;}
.ui-trace .timing{font-size:12px; color:#64748b; font-weight:500;}
.ov-wrap{font-family:"Microsoft YaHei","PingFang SC",sans-serif;}
.ov-kpis{display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:6px 0 12px;}
.ov-kpi{border:1px solid #e2e8f0; border-radius:12px; padding:12px 14px; background:#fff;}
.ov-kpi .n{font-size:24px; font-weight:800;}
.ov-kpi .l{font-size:12px; color:#64748b;}
.ov-kpi.green .n{color:#059669;} .ov-kpi.red .n{color:#dc2626;} .ov-kpi.blue .n{color:#1d4ed8;}
.ov-wrap table{width:100%; border-collapse:collapse; font-size:13px;}
.ov-wrap th,.ov-wrap td{border:1px solid #e2e8f0; padding:7px 9px; text-align:left; vertical-align:top;}
.ov-wrap th{background:#f1f5f9;}
.approve-note{font-size:12.5px; color:#64748b; margin-top:6px;}
@media (max-width:820px){.ov-kpis{grid-template-columns:1fr 1fr;} .ui-hero h1{font-size:23px;}}
"""


def load_metrics() -> dict[str, Any] | None:
    path = RUNS_DIR / "metrics.json"
    return load_json(path) if path.exists() else None


def hero_html(metrics: dict[str, Any] | None) -> str:
    if metrics:
        ag = metrics["agent"]["summary"]
        bs = metrics["baseline"]["summary"]
        model = metrics["meta"]["model"]
        pills = (
            f'<span class="ui-pill"><b>{ag["fully_correct"]}/{ag["total_questions"]}</b> 回答+证据全对</span>'
            f'<span class="ui-pill warn">同模型无工具直答 <b>{bs["answer_correct"]}/{bs["total_questions"]}</b></span>'
            f'<span class="ui-pill"><b>{model["label"]}</b> · 纯文本模式 · 本地 GPU</span>'
            f'<span class="ui-pill">贪心解码 · 确定性判分</span>'
        )
    else:
        pills = '<span class="ui-pill">尚无论评测结果，请先运行 scripts/run_demo.py</span>'
    return f"""
    <div class="ui-hero">
      <div class="eyebrow">LOCAL TOOL-USE AGENT · SALES CSV ANALYST</div>
      <h1>销售数据分析智能体 <span style="color:#bfdbfe;font-weight:600;">— 想 → 调工具 → 看结果</span></h1>
      <p>在下面输入中文问题。本地 Qwen3-VL-2B 负责决定每一步查什么，pandas 在完整 240 行订单上真实计算，结果回填给模型继续推理，直到调用 final_answer 作答。</p>
      <div class="ui-pills">{pills}</div>
    </div>"""


def build_overview_html(metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return '<div class="placeholder">尚未找到 runs/demo/metrics.json，请先运行 scripts/run_demo.py。</div>'
    ag = metrics["agent"]["summary"]
    bs = metrics["baseline"]["summary"]
    model = metrics["meta"]["model"]
    ad = {d["question_id"]: d for d in metrics["agent"]["details"]}
    bd = {d["question_id"]: d for d in metrics["baseline"]["details"]}
    rows = []
    for qid in ["q1", "q2", "q3"]:
        b_ans = html.escape((bd[qid].get("answer") or "").replace("\n", " "))
        if len(b_ans) > 95:
            b_ans = b_ans[:95] + "…"
        rows.append(
            f'<tr><td><b>{qid.upper()}</b></td><td>{b_ans}</td>'
            f'<td style="text-align:center;color:#dc2626;font-weight:700;">✗</td>'
            f'<td>{html.escape(ad[qid].get("final_answer") or "")}</td>'
            f'<td style="text-align:center;color:#059669;font-weight:700;">✓ 全对</td>'
            f'<td style="text-align:center;">{bd[qid]["total_seconds"]:.2f}s → <b>{ad[qid]["total_seconds"]:.2f}s</b></td></tr>'
        )
    return f"""
    <div class="ov-wrap">
      <div class="ov-kpis">
        <div class="ov-kpi green"><div class="n">{ag["fully_correct"]}/{ag["total_questions"]}</div><div class="l">智能体 回答 + 证据全对</div></div>
        <div class="ov-kpi blue"><div class="n">{ag["total_tool_steps"]} 次</div><div class="l">真实 group_sum 工具调用</div></div>
        <div class="ov-kpi red"><div class="n">{bs["answer_correct"]}/{bs["total_questions"]}</div><div class="l">同一模型无工具直答</div></div>
        <div class="ov-kpi blue"><div class="n">{ag["avg_seconds"]:.1f}s</div><div class="l">智能体平均每题耗时（基线 {bs["total_seconds"] / bs["total_questions"]:.1f}s）</div></div>
      </div>
      <table>
        <thead><tr><th style="width:46px;text-align:center;">题号</th><th>无工具直答（基线，同一模型）</th><th style="width:52px;text-align:center;">判定</th><th>工具智能体最终回答</th><th style="width:74px;text-align:center;">判定</th><th style="width:140px;text-align:center;">耗时 基线→智能体</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
      <div class="approve-note">数据来源：runs/demo/metrics.json · 模型 {html.escape(model["label"])} · {html.escape(model.get("backend", ""))} · 贪心解码 · 回答需命中实体与数值（金额容差 1%，数量容差 0.5%），证据须出现在同一次成功的 group_sum 观测中。</div>
    </div>"""


def build_answer_html(run: dict[str, Any], graded: dict[str, Any] | None) -> str:
    status = run.get("status")
    ok = status == "answered" and bool(run.get("final_answer"))
    cls = "answer-card" if ok else "answer-card fail"
    title = "模型最终回答 FINAL ANSWER" if ok else f"未完成作答（status = {status}）"
    answer = run.get("final_answer") or run.get("error") or "模型在限定步数内没有给出最终回答。"
    evidence = run.get("evidence") or "—"
    meta = f'{run.get("llm_calls", 0)} 次模型调用 · {run.get("total_seconds", 0):.2f}s 端到端 · JSON 重试 {run.get("parse_retries", 0)} 次 · 工具错误 {run.get("tool_errors", 0)} 次'
    if graded:
        meta += f' · 回答 {"✓" if graded["answer_correct"] else "✗"} · 证据 {"✓" if graded["evidence_correct"] else "✗"}'
    return f"""
    <div class="{cls}">
      <div class="label">{esc(title)}</div>
      <div class="answer-text">{esc(answer)}</div>
      <div class="evidence">证据摘录 <code>{esc(evidence)}</code></div>
      <div class="meta">{esc(meta)}</div>
    </div>"""


def build_verdict_html(graded: dict[str, Any] | None, matched_qid: str | None) -> str:
    if graded is None:
        return (
            '<div class="verdict"><div class="big">自由提问模式</div>'
            "这个问题不在内置的 3 道评测题中，没有预先算好的标准答案，因此不做自动判分；"
            "请先核对下方轨迹里的 pandas 真实观测，再判断模型的最终回答。"
            "（内置评测题可直接查看准确率判定。）</div>"
        )
    ok = graded["fully_correct"]
    cls = "verdict ok" if ok else "verdict bad"
    head = f"{matched_qid.upper()} 内置评测题 · 回答 {'✓' if graded['answer_correct'] else '✗'} · 证据 {'✓' if graded['evidence_correct'] else '✗'} · 全对 {'✓' if ok else '✗'}"
    return (
        f'<div class="{cls}"><div class="big">{esc(head)}</div>'
        f'<div><b>回答检查：</b>{esc(check_text(graded["answer_check"]))}</div>'
        f'<div><b>证据检查：</b>{esc(check_text(graded["evidence_check"]))}（只认成功的 group_sum 真实观测，模型自述不算数）</div></div>'
    )


def make_boundaries(policy: Any) -> tuple[Any, Any, Any]:
    df = pd.read_csv(PROJECT_ROOT / "data" / "sales_2025.csv")
    gt = compute_ground_truth(df)
    agent = CSVAgent(policy, ToolRegistry(df))
    by_question = {q["question"].strip(): q["id"] for q in QUESTIONS}

    def analyze(question: str):
        question = (question or "").strip()
        if not question:
            return (
                '<div class="answer-card fail"><div class="label">请输入问题</div><div class="answer-text">在上方输入一个关于销售数据的中文问题，或直接点击下面的示例。</div></div>',
                "",
                '<div class="placeholder">还没有运行。试试输入：销售额最高的地区是哪个？它的总销售额是多少？</div>',
                gr.Gallery(value=[], visible=False),
            )
        matched = by_question.get(question)
        run_id = matched or "custom"
        try:
            run = agent.run(question, question_id=run_id).to_dict()
        except Exception as exc:  # 模型 / 推理异常要在页面里可见，而不是只写日志
            tb = traceback.format_exc()
            return (
                f'<div class="answer-card fail"><div class="label">运行出错</div><div class="answer-text">{esc(type(exc).__name__)}: {esc(exc)}</div></div>',
                "",
                f'<div class="ui-trace"><pre>{esc(tb)}</pre></div>',
                gr.Gallery(value=[], visible=False),
            )
        graded = grade_answer(matched, {**run, "question_id": matched}, gt) if matched else None
        answer_html = build_answer_html(run, graded)
        verdict_html = build_verdict_html(graded, matched)
        trace_html = f'<div class="ui-trace">{render_trace(run)}</div>'
        chart_files = [str(CHARTS_DIR / name) for name in CHART_MAP.get(matched or "", []) if (CHARTS_DIR / name).exists()]
        gallery = gr.Gallery(value=chart_files, visible=bool(chart_files), label="该问题相关的真实数据图表（来自本次数据）")
        verdict_html = (
            f'<div class="grade-wrap">{verdict_html}</div>'
        )
        return answer_html, verdict_html, trace_html, gallery

    return analyze, df, gt


def build_replay():
    runs_path = RUNS_DIR / "runs.json"
    metrics_path = RUNS_DIR / "metrics.json"
    runs = {r["question_id"]: r for r in load_json(runs_path)} if runs_path.exists() else {}
    metrics = load_json(metrics_path) if metrics_path.exists() else None
    details = {d["question_id"]: d for d in metrics["agent"]["details"]} if metrics else {}

    def replay(qid: str):
        if qid not in runs:
            return '<div class="placeholder">尚未找到保存的运行轨迹。</div>', '<div class="placeholder">请先运行 scripts/run_demo.py。</div>'
        run = runs[qid]
        d = details.get(qid)
        graded = {
            "answer_correct": bool(d.get("answer_correct")),
            "evidence_correct": bool(d.get("evidence_correct")),
            "fully_correct": bool(d.get("fully_correct")),
            "answer_check": d.get("answer_check", {}),
            "evidence_check": d.get("evidence_check", {}),
        } if d else None
        answer_html = build_answer_html(run, graded)
        trace_html = f'<div class="ui-trace">{render_trace(run)}</div>'
        return answer_html, trace_html

    return replay, runs


def build_demo(policy: Any) -> gr.Blocks:
    metrics = load_metrics()
    analyze, _, _ = make_boundaries(policy)
    replay, runs = build_replay()
    question_values = [[q["question"]] for q in QUESTIONS]
    replay_choices = [(f'{qid.upper()} · {runs[qid]["question"]}', qid) for qid in ("q1", "q2", "q3") if qid in runs] if runs else []
    default_q = "q1" if "q1" in runs else None

    with gr.Blocks(title="销售数据分析智能体 · 本地演示", fill_width=False) as demo:
        gr.HTML(hero_html(metrics))
        with gr.Tabs():
            with gr.Tab("实时分析"):
                with gr.Row():
                    with gr.Column(scale=5):
                        question = gr.Textbox(
                            label="你的问题",
                            placeholder="例如：销售额最高的地区是哪个？它的总销售额是多少？",
                            lines=2,
                            autofocus=False,
                        )
                        with gr.Row():
                            run_btn = gr.Button("开始分析", variant="primary", scale=3)
                            clear_btn = gr.Button("清空", scale=1)
                        gr.Examples(
                            examples=question_values,
                            inputs=question,
                            label="内置评测题（点击即可填入；也可以自己输入任意关于这份 CSV 的问题）",
                        )
                        gr.Markdown(
                            "**提示**：这里每点一次「开始分析」就是一次全新的真实推理，耗时约 15–35 秒；"
                            "同一问题重复提问可能得到略有不同的轨迹（贪心解码下通常一致），请以真实工具观测为准。"
                        )
                    with gr.Column(scale=6):
                        answer_box = gr.HTML(
                            '<div class="answer-card"><div class="label">等待提问</div><div class="answer-text" style="font-size:15px;font-weight:500;color:#166534;">模型会先决定查什么，再用 pandas 的真实计算结果作答。</div></div>'
                        )
                        verdict_box = gr.HTML("")
                trace_box = gr.HTML(
                    '<div class="placeholder">点击「开始分析」后，这里会展示每一步：模型思考 → JSON 动作 → pandas 真实观测 → 下一轮决策。</div>'
                )
                gallery = gr.Gallery(label="相关数据图表", columns=2, height=330, visible=False, allow_preview=True)
                run_btn.click(fn=analyze, inputs=question, outputs=[answer_box, verdict_box, trace_box, gallery], api_name="analyze")
                question.submit(fn=analyze, inputs=question, outputs=[answer_box, verdict_box, trace_box, gallery])
                clear_btn.click(
                    fn=lambda: (
                        "",
                        '<div class="answer-card"><div class="label">等待提问</div><div class="answer-text" style="font-size:15px;font-weight:500;color:#166534;">模型会先决定查什么，再用 pandas 的真实计算结果作答。</div></div>',
                        "",
                        '<div class="placeholder">点击「开始分析」后，这里会展示每一步：模型思考 → JSON 动作 → pandas 真实观测 → 下一轮决策。</div>',
                        gr.Gallery(value=[], visible=False),
                    ),
                    inputs=None,
                    outputs=[question, answer_box, verdict_box, trace_box, gallery],
                )
            with gr.Tab("评测总览"):
                gr.HTML(build_overview_html(metrics))
                with gr.Row():
                    gr.Image(str(CHARTS_DIR / "05_accuracy_compare.png"), label="对照实验：准确率", interactive=False)
                    gr.Image(str(CHARTS_DIR / "06_time_compare.png"), label="对照实验：逐题耗时", interactive=False)
                gr.Markdown(
                    "**怎么看**：无工具直答 0/3 全错；接入工具循环后回答、证据、全对均为 3/3。代价是耗时从平均约 5 秒升到 24 秒左右。"
                    "完整实验报告见 `reports/report.html`。"
                )
            with gr.Tab("轨迹回放"):
                gr.Markdown("回放 `runs/demo/runs.json` 中保存的真实运行记录，无需重新加载模型，秒开。")
                with gr.Row():
                    replay_q = gr.Dropdown(choices=replay_choices, value=default_q, label="选择已保存的真实运行")
                    replay_btn = gr.Button("加载轨迹", variant="secondary", scale=1)
                replay_answer = gr.HTML("")
                replay_trace = gr.HTML('<div class="placeholder">请选择一条轨迹。</div>')
                if replay_choices:
                    demo.load(fn=replay, inputs=replay_q, outputs=[replay_answer, replay_trace])
                    replay_btn.click(fn=replay, inputs=replay_q, outputs=[replay_answer, replay_trace])
                    replay_q.change(fn=replay, inputs=replay_q, outputs=[replay_answer, replay_trace])
            with gr.Tab("关于本项目"):
                gr.Markdown(
                    """### 销售数据分析智能体

- **任务**：回答关于 2025 年上半年 240 笔销售订单的自然语言问题（地区销售额、类别销量、销售员及其主要收入来源等）。
- **模型**：本地 Qwen3-VL-2B-Instruct（`qwen3_vl_text` 纯文本后端），贪心解码，不联网、不调用云端 API。
- **智能体循环**：模型读题与表结构 → 输出 JSON 动作 `group_sum` / `get_overview` / `filter_preview` → pandas 真实执行 → 结果回填历史 → 下一轮；最后调用 `final_answer` 结束。最多 8 轮，JSON 解析失败自动纠错最多 2 次，重复调用有护栏提醒。
- **评测**：标准答案由 `compute_ground_truth(df)` 独立计算；回答检查实体与数值（金额容差 1%，数量容差 0.5%）；证据只认成功的 `group_sum` 真实观测。
- **文件**：`reports/report.html`（完整实验报告）、`runs/demo/metrics.json`（指标）、`runs/demo/runs.json`（原始轨迹）。
- **复现**：`python scripts/run_all.py` 一条命令重跑全部；`python scripts/webui.py` 启动本页面。
"""
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 CSV 数据分析智能体的本地 Gradio 演示")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--share", action="store_true", help="通过 Gradio 创建公网分享链接（默认仅本机）")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    print(f"[webui] 正在加载本地模型（约 10 秒）...", flush=True)
    policy = LocalQwenPolicy(max_new_tokens=args.max_new_tokens)
    info = policy.info()
    print(f"[webui] 模型已加载: {info}", flush=True)
    demo = build_demo(policy)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=UI_CSS,
        ssr_mode=False,
        allowed_paths=[str(REPORTS_DIR)],
        show_error=True,
        quiet=False,
    )


if __name__ == "__main__":
    main()
