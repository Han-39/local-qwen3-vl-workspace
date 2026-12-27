"""一键演示：同一本地 Qwen 模型，先做“无工具直答”基线，再跑 CSV 数据分析智能体，并自动判分。

运行（在 csv_analyst 目录、项目虚拟环境下）：
    python scripts/run_demo.py --out runs/demo
产物：
    runs/demo/baseline.json   基线逐题回答
    runs/demo/runs.json       智能体逐题完整轨迹（含每一步 thought / 动作 / 观测）
    runs/demo/metrics.json    标准答案 + 基线/智能体指标 + 模型信息（供报告和图表使用）
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import CSVAgent  # noqa: E402
from agent.baseline import run_baseline  # noqa: E402
from agent.dataset import load_sales  # noqa: E402
from agent.evaluate import (  # noqa: E402
    QUESTIONS,
    compute_ground_truth,
    evaluate_baseline,
    evaluate_runs,
)
from agent.policy import LocalQwenPolicy  # noqa: E402
from agent.tools import ToolRegistry  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="CSV 数据分析智能体一键演示与评测")
    parser.add_argument("--model", default=None, help="本地模型目录（默认 Qwen3-VL-2B-Instruct，纯文本模式）")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "demo"))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--only-agent", action="store_true", help="复用 out 目录中已有的 baseline.json，只重跑智能体")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    df = load_sales()
    gt = compute_ground_truth(df)
    _write_json(out_dir / "ground_truth.json", gt)
    print(f"[data] {len(df)} 行 × {len(df.columns)} 列；标准答案已计算", flush=True)

    print("[model] 正在加载本地模型 ...", flush=True)
    policy = LocalQwenPolicy(model_dir=args.model, max_new_tokens=args.max_new_tokens)
    print(f"[model] 加载完成 {policy.load_seconds}s，后端={policy.backend}，设备={policy.device}", flush=True)

    # ---- 1) 无工具直答基线（同一模型、同一 GPU） ----
    baseline_path = out_dir / "baseline.json"
    if args.only_agent and baseline_path.exists():
        baseline_runs = json.loads(baseline_path.read_text(encoding="utf-8"))
        print("[baseline] 复用已有 baseline.json", flush=True)
    else:
        print("[baseline] 无工具直答 ...", flush=True)
        baseline_runs = run_baseline(policy, df)
        _write_json(baseline_path, baseline_runs)
    baseline_eval = evaluate_baseline(baseline_runs, gt)
    print(f"[baseline] 回答正确 {baseline_eval['summary']['answer_correct']}/{baseline_eval['summary']['total_questions']}", flush=True)

    # ---- 2) 工具智能体 ----
    tools = ToolRegistry(df)
    agent = CSVAgent(policy=policy, tools=tools, max_steps=args.max_steps, max_new_tokens=args.max_new_tokens)
    runs: list[dict[str, Any]] = []
    for q in QUESTIONS:
        print(f"[agent] {q['id']} {q['question']}", flush=True)
        run = agent.run(q["question"], question_id=q["id"]).to_dict()
        runs.append(run)
        ans = (run.get("final_answer") or "").replace("\n", " ")
        print(
            f"        status={run['status']} steps={len(run['steps'])} llm_calls={run['llm_calls']} "
            f"time={run['total_seconds']}s answer={ans[:80]}",
            flush=True,
        )
    _write_json(out_dir / "runs.json", runs)
    agent_eval = evaluate_runs(runs, gt)
    s = agent_eval["summary"]
    print(
        f"[agent] answered={s['answered']}/{s['total_questions']} answer={s['answer_correct']} "
        f"evidence={s['evidence_correct']} fully={s['fully_correct']} time={s['total_seconds']}s",
        flush=True,
    )

    model_info = policy.info()
    gpu_info: dict[str, Any] = {}
    if policy.device == "cuda":
        try:
            gpu_info = {
                "gpu_name": policy.torch.cuda.get_device_name(0),
                "gpu_total_memory_gb": round(policy.torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
            }
        except Exception:  # 仅用于报告展示，查询失败不影响评测结果
            gpu_info = {}
    metrics: dict[str, Any] = {
        "meta": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "project": "csv_analyst",
            "title": "CSV 数据分析智能体",
            "model": model_info,
            "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "max_steps": args.max_steps},
            "platform": {"python": platform.python_version(), "os": platform.platform()},
            "gpu": gpu_info,
            "elapsed_seconds": round(time.time() - t_all, 2),
            "data_file": "data/sales_2025.csv",
            "rows": int(len(df)),
            "questions_file": "agent/evaluate.py",
        },
        "dataset": {"rows": int(len(df)), "columns": list(df.columns), "path": "data/sales_2025.csv"},
        "ground_truth": gt,
        "baseline": {
            "summary": baseline_eval["summary"],
            "details": baseline_eval["details"],
            "runs": baseline_runs,
        },
        "agent": {
            "summary": s,
            "details": agent_eval["details"],
            "runs": runs,
        },
    }
    _write_json(out_dir / "metrics.json", metrics)
    print(f"[done] 结果已写入 {out_dir / 'metrics.json'}（总耗时 {metrics['meta']['elapsed_seconds']}s）", flush=True)


if __name__ == "__main__":
    main()
