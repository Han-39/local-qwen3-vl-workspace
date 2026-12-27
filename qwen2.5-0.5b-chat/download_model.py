"""Download Qwen2.5-0.5B-Instruct into this project's models directory.

Idempotent and resumable: an already complete local copy is detected without
network. ModelScope is tried first, then the Hugging Face mirror. Both download
into a staging directory; core files are promoted only after size validation.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from chat_logic import MODEL_NAME, MODEL_REPO, REQUIRED_MODEL_FILES, missing_model_files


APP_DIR = Path(__file__).resolve().parent
TARGET_DIR = APP_DIR / "models" / MODEL_NAME
STAGING_ROOT = APP_DIR / "models" / ".downloads"
COMPLETE_MARKER = ".download_complete.json"

# Exact sizes of the downloaded Qwen2.5-0.5B-Instruct files. A truncated file
# left by an interrupted download must never be treated as a ready model.
EXPECTED_SIZES = {
    "model.safetensors": 988_097_824,
    "tokenizer.json": 7_031_645,
    "vocab.json": 2_776_833,
    "merges.txt": 1_671_839,
}


def validate_directory(directory: Path, *, strict: bool = True) -> list[str]:
    issues = missing_model_files(directory)
    if not strict:
        return issues
    for name, expected in EXPECTED_SIZES.items():
        path = directory / name
        if path.is_file() and path.stat().st_size != expected:
            issues.append(
                f"{name}（大小 {path.stat().st_size}，应为 {expected}，可能不完整）"
            )
    # Small JSON files should at least parse; this catches truncated configs.
    for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            continue
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            issues.append(f"{name}（无法解析：{exc}）")
    return list(dict.fromkeys(issues))


def write_marker(directory: Path) -> None:
    marker = {
        "model": MODEL_REPO,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "verified_sizes": EXPECTED_SIZES,
    }
    (directory / COMPLETE_MARKER).write_text(
        json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def promote_staged_model(stage: Path) -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for source in stage.iterdir():
        if not source.is_file():
            continue
        destination = TARGET_DIR / source.name
        os.replace(source, destination)
    write_marker(TARGET_DIR)


def _download_modelscope(stage: Path) -> None:
    from modelscope import snapshot_download

    print("正在从 ModelScope 下载模型（大文件约 988 MB，支持断点续传）…", flush=True)
    snapshot_download(MODEL_REPO, local_dir=str(stage))


def _download_hf_mirror(stage: Path) -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import snapshot_download

    print(
        "ModelScope 不可用，正在从 Hugging Face 镜像 "
        f"{os.environ['HF_ENDPOINT']} 下载模型…",
        flush=True,
    )
    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=str(stage),
        endpoint=os.environ["HF_ENDPOINT"],
        max_workers=4,
    )


def main() -> int:
    print("=" * 64, flush=True)
    print(f"检查本地模型：{TARGET_DIR}", flush=True)
    print("=" * 64, flush=True)

    issues = validate_directory(TARGET_DIR)
    if not issues:
        write_marker(TARGET_DIR)
        print("本地模型已存在且文件大小校验通过，无需重新下载。", flush=True)
        return 0

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for label, downloader in (
        ("modelscope", _download_modelscope),
        ("hf-mirror", _download_hf_mirror),
    ):
        stage = STAGING_ROOT / label / MODEL_NAME
        stage.mkdir(parents=True, exist_ok=True)
        try:
            downloader(stage)
            stage_issues = validate_directory(stage, strict=True)
            if stage_issues:
                raise RuntimeError("下载后的文件校验失败：" + "；".join(stage_issues))
        except KeyboardInterrupt:
            print("\n下载已取消。已下载的分片会保留，重新运行本脚本可继续。", flush=True)
            return 130
        except Exception as exc:
            message = f"{label} 下载失败：{type(exc).__name__}: {exc}"
            print(f"[警告] {message}", flush=True)
            errors.append(message)
            continue

        promote_staged_model(stage)
        shutil.rmtree(stage, ignore_errors=True)
        final_issues = validate_directory(TARGET_DIR, strict=True)
        if final_issues:
            print("[错误] 模型文件已下载，但最终校验失败：" + "；".join(final_issues), flush=True)
            return 1
        print(f"模型下载完成并校验通过：{TARGET_DIR}", flush=True)
        return 0

    print("\n[错误] 模型未能下载完成。", flush=True)
    for message in errors:
        print("  - " + message, flush=True)
    print("请检查网络后重新运行 setup.bat 或 download_model.py；已下载的分片不会丢失。", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
