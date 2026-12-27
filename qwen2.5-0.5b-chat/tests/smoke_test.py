"""Offline integration smoke test: load the local model and generate once.

Run:
    .venv\\Scripts\\python.exe tests\\smoke_test.py
    .venv\\Scripts\\python.exe tests\\smoke_test.py --require-cuda
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import DEFAULT_MODEL_DIR, LocalQwenChat  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="fail instead of silently passing when CUDA is not in use",
    )
    args = parser.parse_args()

    import torch

    from chat_logic import missing_model_files

    print(f"torch          : {torch.__version__} (cuda build: {torch.version.cuda})")
    print(f"cuda available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        capability = ".".join(map(str, torch.cuda.get_device_capability(0)))
        print(f"cuda device    : {name} (compute capability {capability})")
    try:
        import gradio
        import transformers
        import accelerate

        print(
            f"versions       : transformers {transformers.__version__}, "
            f"gradio {gradio.__version__}, accelerate {accelerate.__version__}"
        )
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"version lookup warning: {exc}")

    issues = missing_model_files(DEFAULT_MODEL_DIR)
    if issues:
        print(f"FAIL: local model incomplete: {issues}")
        return 2

    print(f"model dir      : {DEFAULT_MODEL_DIR}")
    try:
        engine = LocalQwenChat(DEFAULT_MODEL_DIR, device_preference="auto")
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"FAIL: could not load local model: {type(exc).__name__}: {exc}")
        return 1

    print(f"runtime device : {engine.device_label}")
    if args.require_cuda and not engine.using_cuda:
        print("FAIL: --require-cuda was requested but inference is running on CPU")
        return 3

    prompt = "请用一句简短的中文介绍你自己。"
    final = ""
    chunks = 0
    try:
        for partial in engine.stream_reply(
            prompt,
            history=[],
            temperature=0.0,
            top_p=0.9,
            max_new_tokens=64,
        ):
            chunks += 1
            final = partial
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"FAIL: generation raised {type(exc).__name__}: {exc}")
        return 1

    print(f"stream chunks  : {chunks}")
    print(f"reply          : {final!r}")
    if not final.strip() or chunks == 0 or final.lstrip().startswith("⚠️"):
        print("FAIL: empty reply")
        return 1
    if "无法处理本次输入" in final or "模型生成时出错" in final or "模型没有返回文字" in final:
        print("FAIL: backend returned an error message instead of a reply")
        return 1
    if not re.search(r"[\u4e00-\u9fff]", final):
        print("FAIL: reply contains no Chinese characters")
        return 1
    print("PASS: offline local model loaded and replied in Chinese with greedy decoding.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
