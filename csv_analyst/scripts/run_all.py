"""一条命令跑通：本地模型推理（基线 + 智能体）→ 图表 → HTML 实验报告。

用法（在 csv_analyst 目录下）:
    ..\\.venv\\Scripts\\python.exe scripts\\run_all.py            # 全量重跑（约 2 分钟，取决于 GPU）
    ..\\.venv\\Scripts\\python.exe scripts\\run_all.py --reuse    # 复用 runs/demo 已有结果，只重绘图表与报告
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
RUNS_DIR = PROJECT_ROOT / "runs" / "demo"
REPORTS_DIR = PROJECT_ROOT / "reports"


def run_step(title: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> float:
    print(f"\n=== {title} ===", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    if extra_env:
        env.update(extra_env)
    started = time.perf_counter()
    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise SystemExit(f"[run_all] 步骤失败（exit={completed.returncode}）：{title}")
    print(f"--- {title} 完成，用时 {elapsed:.1f}s", flush=True)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="CSV 数据分析智能体：一键全流程")
    parser.add_argument("--reuse", action="store_true", help="复用 runs/demo 已有运行结果，不重新推理")
    parser.add_argument("--model", default=None, help="覆盖模型目录（透传给 run_demo.py）")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    python = sys.executable
    started = time.perf_counter()

    if args.reuse:
        missing = [name for name in ("metrics.json", "runs.json", "baseline.json") if not (RUNS_DIR / name).exists()]
        if missing:
            raise SystemExit(f"[run_all] --reuse 需要已有运行结果，但缺少：{', '.join(missing)}；请去掉 --reuse 全量运行一次。")
        print(f"[run_all] 复用已有结果：{RUNS_DIR}")
    else:
        cmd = [python, "-u", str(SCRIPTS / "run_demo.py"), "--out", str(RUNS_DIR), "--max-new-tokens", str(args.max_new_tokens)]
        if args.model:
            cmd += ["--model", args.model]
        run_step("1/3 本地模型推理：无工具基线 + 工具智能体（真实运行）", cmd)

    run_step(
        "2/3 生成图表",
        [python, str(SCRIPTS / "charts.py"), "--metrics", str(RUNS_DIR / "metrics.json"), "--out", str(REPORTS_DIR / "charts")],
    )
    run_step(
        "3/3 生成 HTML 实验报告",
        [
            python,
            str(SCRIPTS / "build_report.py"),
            "--runs-dir", str(RUNS_DIR),
            "--charts", str(REPORTS_DIR / "charts"),
            "--out", str(REPORTS_DIR / "report.html"),
        ],
    )
    print(f"\n[run_all] 全部完成，总用时 {time.perf_counter() - started:.1f}s")
    print(f"  实验报告: {REPORTS_DIR / 'report.html'}")
    print(f"  图表目录: {REPORTS_DIR / 'charts'}")
    print(f"  运行记录: {RUNS_DIR}")
    print(f"  交互演示: {python} {SCRIPTS / 'webui.py'}")


if __name__ == "__main__":
    main()
