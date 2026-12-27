"""Small, dependency-free helpers shared by the app, downloader, and tests."""

from __future__ import annotations

import math
import socket
from pathlib import Path


MODEL_NAME = "Qwen3-VL-2B-Instruct"
MODEL_REPO = "Qwen/Qwen3-VL-2B-Instruct"

DEFAULT_SYSTEM_PROMPT = (
    "你是一个运行在用户本机的中文多模态 AI 助手，可以理解用户上传的图片和文字。"
    "请仔细观察图片，用准确、自然、简洁的中文回答；"
    "图片看不清、信息不足或不确定时明确说明，不要编造。"
)

DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_NEW_TOKENS = 512
MAX_NEW_TOKENS_LIMIT = 2048
MIN_NEW_TOKENS_LIMIT = 32
CONTEXT_TOKEN_LIMIT = 6144

# Files that must be present before the application tries to load the model.
REQUIRED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)
# The pinned snapshot's weights are 4,255,140,312 bytes; the downloader checks
# the exact size, while this lower bound only flags obviously partial files.
MIN_WEIGHTS_BYTES = 4_200_000_000


class PromptTooLongError(ValueError):
    """Raised when the newest question alone does not fit in the budget."""


def _content_to_text(content: object) -> str:
    """Normalise Gradio's plain-string or rich message content to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def prepare_messages(
    history: list[dict] | None,
    user_message: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build a clean model conversation from system, history, and new input."""
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("消息不能为空。")

    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role")
        if role not in ("user", "assistant"):
            continue
        content = _content_to_text(entry.get("content")).strip()
        if content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": user_message.strip()})
    return messages


def trim_messages_to_budget(
    messages: list[dict[str, str]],
    max_input_tokens: int,
    count_tokens,
) -> list[dict[str, str]]:
    """Drop oldest complete Q&A rounds while pinning the system + latest turn.

    ``count_tokens`` receives a message list and returns its token count using
    the model's real chat template. The input ``messages`` is not mutated.
    """
    if max_input_tokens <= 0:
        raise ValueError("输入 token 预算必须大于 0。")
    if not messages:
        raise ValueError("消息列表不能为空。")

    trimmed = list(messages)
    if count_tokens(trimmed) <= max_input_tokens:
        return trimmed

    has_system = trimmed[0].get("role") == "system"
    while len(trimmed) > (2 if has_system else 1):
        # The last item is always the newest user message; never remove it.
        first_dialogue = 1 if trimmed[0].get("role") == "system" else 0
        if first_dialogue >= len(trimmed) - 1:
            break
        trimmed.pop(first_dialogue)
        # Remove the matching assistant reply of the dropped user turn.
        if (
            first_dialogue < len(trimmed) - 1
            and trimmed[first_dialogue].get("role") == "assistant"
        ):
            trimmed.pop(first_dialogue)
        if count_tokens(trimmed) <= max_input_tokens:
            return trimmed

    required = count_tokens(trimmed)
    raise PromptTooLongError(
        f"这条消息加上系统提示约占 {required} tokens，超过当前输入的 "
        f"{max_input_tokens} tokens 上限。请缩短问题或调小“最大回复长度”后重试。"
    )


def generation_params(
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict:
    """Validate UI controls and return Hugging Face ``generate`` kwargs."""
    try:
        temp = float(temperature)
        p = float(top_p)
        max_new = int(max_new_tokens)
    except (TypeError, ValueError) as exc:
        raise ValueError("生成参数必须是数字。") from exc
    if not math.isfinite(temp) or not math.isfinite(p):
        raise ValueError("温度与 Top-p 必须是有限数字。")

    temp = min(max(temp, 0.0), 2.0)
    p = min(max(p, 0.05), 1.0)
    max_new = min(max(max_new, MIN_NEW_TOKENS_LIMIT), MAX_NEW_TOKENS_LIMIT)
    params: dict = {"max_new_tokens": max_new}
    if temp == 0.0:
        params["do_sample"] = False
    else:
        params["do_sample"] = True
        params["temperature"] = temp
        params["top_p"] = p
    return params


def missing_model_files(model_dir: str | Path) -> list[str]:
    """Return human-readable problems keeping a model directory from loading."""
    root = Path(model_dir)
    issues: list[str] = []
    for name in REQUIRED_MODEL_FILES:
        path = root / name
        if not path.is_file():
            issues.append(name)
        elif path.stat().st_size == 0:
            issues.append(f"{name}（空文件）")
    weights = root / "model.safetensors"
    if weights.is_file() and 0 < weights.stat().st_size < MIN_WEIGHTS_BYTES:
        issues.append("model.safetensors（文件不完整，可能下载中断）")
    return issues


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def find_free_port(
    host: str,
    preferred: int,
    *,
    probe=_port_is_free,
    max_tries: int = 50,
) -> int:
    """Pick the preferred local port, or the next free one when it is busy."""
    if not (1 <= int(preferred) <= 65535):
        raise ValueError("端口必须在 1–65535 之间。")
    for port in range(int(preferred), min(65536, int(preferred) + max_tries)):
        if probe(host, port):
            return port
    raise OSError(f"{preferred} 之后的 {max_tries} 个端口都不可用，请通过 QWEN_CHAT_PORT 指定端口。")


def describe_generation_error(exc: BaseException) -> str:
    """Translate a backend exception into a friendly, non-fatal chat message."""
    name = type(exc).__name__
    if "outofmemory" in name.lower():
        return "显存或内存不足，本次生成已中止。请关闭其他占用显存的程序，或调小“最大回复长度”后重试。"
    return f"模型生成时出错（{name}），本次回复已中止。请查看终端日志后重试。"
