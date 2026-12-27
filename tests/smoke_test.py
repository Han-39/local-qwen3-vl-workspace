"""Offline integration smoke test: load Qwen3-VL and chat with text + images.

Run:
    .venv/Scripts/python.exe tests/smoke_test.py
    .venv/Scripts/python.exe tests/smoke_test.py --require-cuda

The test generates a left-red / right-blue picture locally, asks about it,
then asks a follow-up that must still see the image kept in chat history.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import DEFAULT_MODEL_DIR, LocalQwenChat  # noqa: E402

ERROR_MARKERS = ("无法处理本次输入", "模型生成时出错", "模型没有返回文字")
IMAGE_QUESTION = "这是一张测试图片，由左右两种纯色组成。请只回答：左半边和右半边分别是什么颜色？"


def make_test_image(directory: Path) -> Path:
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "left-red-right-blue.png"
    image = Image.new("RGB", (960, 480), (30, 70, 220))
    image.paste((220, 30, 30), (0, 0, 480, 480))
    image.save(path)
    return path


def run_turn(engine, label: str, message, history: list[dict], max_new_tokens: int):
    """Stream one turn; return (final_text, chunk_count, first_token_s, total_s)."""
    started = time.perf_counter()
    first_token_at = None
    final = ""
    chunks = 0
    for partial in engine.stream_reply(
        message,
        history=history,
        temperature=0.0,
        top_p=0.9,
        max_new_tokens=max_new_tokens,
    ):
        chunks += 1
        final = partial
        if first_token_at is None and final.strip():
            first_token_at = time.perf_counter()
    total = time.perf_counter() - started
    first = (first_token_at - started) if first_token_at is not None else total
    print(
        f"[{label}] chunks={chunks} first_token={first:.2f}s total={total:.2f}s",
        flush=True,
    )
    print(f"[{label}] reply={final!r}", flush=True)
    return final, chunks, first, total


def has_error(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith("⚠️") or any(marker in text for marker in ERROR_MARKERS)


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
        import accelerate
        import gradio
        import PIL
        import transformers

        print(
            f"versions       : transformers {transformers.__version__}, "
            f"gradio {gradio.__version__}, accelerate {accelerate.__version__}, "
            f"Pillow {PIL.__version__}"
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
    print(f"processor      : {type(engine.processor).__name__}")
    if args.require_cuda and not engine.using_cuda:
        print("FAIL: --require-cuda was requested but inference is running on CPU")
        return 3

    try:
        text_reply, text_chunks, _, _ = run_turn(
            engine,
            "text",
            "请用一句简短的中文介绍你自己。",
            history=[],
            max_new_tokens=64,
        )
        if not text_reply.strip() or text_chunks == 0 or has_error(text_reply):
            print("FAIL: text turn returned no usable reply")
            return 1
        if not re.search(r"[\u4e00-\u9fff]", text_reply):
            print("FAIL: text reply contains no Chinese characters")
            return 1

        image_path = make_test_image(PROJECT_ROOT / ".cache" / "demo-images")
        print(f"test image     : {image_path}", flush=True)
        image_message = {"text": IMAGE_QUESTION, "files": [str(image_path)]}
        image_reply, image_chunks, _, _ = run_turn(
            engine,
            "image",
            image_message,
            history=[],
            max_new_tokens=96,
        )
        if not image_reply.strip() or image_chunks == 0 or has_error(image_reply):
            print("FAIL: image turn returned no usable reply")
            return 1
        if "红" not in image_reply or "蓝" not in image_reply:
            print("FAIL: image reply did not identify both the red and blue halves")
            return 1

        image_history = [
            {
                "role": "user",
                "content": [{"path": str(image_path)}, {"type": "text", "text": IMAGE_QUESTION}],
            },
            {"role": "assistant", "content": image_reply},
        ]
        followup_reply, followup_chunks, _, _ = run_turn(
            engine,
            "followup",
            {"text": "请只回答：图片右半边是什么颜色？", "files": []},
            history=image_history,
            max_new_tokens=48,
        )
        if not followup_reply.strip() or followup_chunks == 0 or has_error(followup_reply):
            print("FAIL: follow-up turn returned no usable reply")
            return 1
        if "蓝" not in followup_reply or "红" in followup_reply:
            print("FAIL: follow-up did not use the image kept in history")
            return 1
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"FAIL: generation raised {type(exc).__name__}: {exc}")
        return 1

    if engine.using_cuda:
        try:
            torch.cuda.synchronize()
            allocated = torch.cuda.max_memory_allocated() / (1024**3)
            reserved = torch.cuda.max_memory_reserved() / (1024**3)
            print(f"cuda max memory: allocated={allocated:.2f} GiB, reserved={reserved:.2f} GiB")
        except Exception as exc:  # pragma: no cover - diagnostic only
            print(f"cuda memory lookup warning: {exc}")

    print(
        "PASS: offline Qwen3-VL loaded; text, image understanding and image-history "
        "follow-up all worked in Chinese with greedy decoding."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
