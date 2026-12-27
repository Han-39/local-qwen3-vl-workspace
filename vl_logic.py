"""Pure helpers for the local Qwen3-VL multimodal chat.

Nothing in this module loads Torch or the model, so most behaviour can be
tested quickly. Images are normalised with Pillow before they reach the
visual processor, which keeps the CPU and GPU cost bounded on an 8 GB GPU.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps, UnidentifiedImageError

from chat_logic import DEFAULT_SYSTEM_PROMPT


MAX_IMAGES_PER_MESSAGE = 3
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 786_432  # about 768 visual tokens at a 32x32 merged patch
MAX_IMAGE_SIDE = 2048
MAX_SOURCE_PIXELS = 80_000_000
IMAGE_SIZE_STEP = 32
ALLOWED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP", "GIF"})

DEFAULT_IMAGE_PROMPT = "请描述图片内容。"


class MultimodalInputError(ValueError):
    """A user-facing problem with the submitted text or attachments."""


class ImageInputError(MultimodalInputError):
    """A user-facing problem with one image attachment."""


@dataclass(frozen=True)
class PreparedImage:
    """A normalised image ready to pass to the Qwen3-VL processor."""

    image: Image.Image
    source_width: int
    source_height: int

    @property
    def estimated_visual_tokens(self) -> int:
        """Approximate grid size; the real count comes from the processor."""
        width = max(1, round(self.image.width / IMAGE_SIZE_STEP))
        height = max(1, round(self.image.height / IMAGE_SIZE_STEP))
        return width * height


def _path_from_file_item(item: object) -> str | None:
    """Extract a local path from Gradio's file objects and tuples."""
    if isinstance(item, (str, Path)):
        value = str(item).strip()
        return value or None
    if isinstance(item, dict):
        for key in ("path", "file", "name"):
            value = item.get(key)
            if isinstance(value, (str, Path)) and str(value).strip():
                return str(value).strip()
        return None
    if isinstance(item, (tuple, list)) and item:
        first = item[0]
        if isinstance(first, (str, Path)) and str(first).strip():
            return str(first).strip()
    return None


def _split_history_content(content: object) -> tuple[list[str], list[str]]:
    """Return non-empty text parts and image paths from Gradio content.

    Gradio may hand back plain strings, OpenAI-style content parts, or its
    older ``{"path": ...}`` file items inside a list. All three are accepted.
    """
    texts: list[str] = []
    images: list[str] = []

    if isinstance(content, str):
        if content.strip():
            texts.append(content.strip())
        return texts, images

    if not isinstance(content, (list, tuple)):
        return texts, images

    for item in content:
        if isinstance(item, str):
            if item.strip():
                texts.append(item.strip())
            continue
        if isinstance(item, dict):
            kind = item.get("type")
            if kind == "text":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
                continue
            if kind in (None, "image", "file"):
                path = _path_from_file_item(item)
                if path:
                    images.append(path)
                continue
            # Audio/video or assistant-generated components are out of scope.
            continue
        if isinstance(item, (tuple, list)):
            path = _path_from_file_item(item)
            if path:
                images.append(path)
    return texts, images


def parse_multimodal_message(message: object) -> tuple[str, list[str]]:
    """Normalise the latest message from ``gr.MultimodalTextbox``."""
    if isinstance(message, str):
        return message.strip(), []
    if not isinstance(message, dict):
        raise MultimodalInputError("无法识别的消息格式，请重新输入。")

    raw_text = message.get("text")
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    raw_files = message.get("files") or []
    if isinstance(raw_files, (str, Path)):
        raw_files = [raw_files]
    if not isinstance(raw_files, (list, tuple)):
        raw_files = []

    files: list[str] = []
    for item in raw_files:
        path = _path_from_file_item(item)
        if path:
            files.append(path)
    return text, files


def _user_content(text: str, images: Iterable[str]) -> list[dict[str, str]]:
    parts: list[dict[str, str]] = [
        {"type": "image", "path": path} for path in images
    ]
    if text:
        parts.append({"type": "text", "text": text})
    return parts


def build_vl_messages(
    history: list[dict] | None,
    message: object,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Build clean role/content messages for the multimodal processor.

    System and assistant messages carry strings, while user messages carry a
    list of image/text parts. Image attachments in history are preserved so a
    follow-up question can still refer to an earlier picture.
    """
    text, files = parse_multimodal_message(message)
    if len(files) > MAX_IMAGES_PER_MESSAGE:
        raise ImageInputError(
            f"每条消息最多发送 {MAX_IMAGES_PER_MESSAGE} 张图片，请减少后重试。"
        )
    if not text and not files:
        raise MultimodalInputError("请输入问题或添加图片。")
    if files and not text:
        text = DEFAULT_IMAGE_PROMPT

    messages: list[dict[str, Any]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role")
        if role not in ("user", "assistant"):
            continue
        texts, images = _split_history_content(entry.get("content"))
        joined = "\n".join(texts).strip()
        if role == "assistant":
            # The model only returns text; ignore any stray attachments.
            if joined:
                messages.append({"role": "assistant", "content": joined})
            continue

        if images and not joined:
            joined = DEFAULT_IMAGE_PROMPT
        if not joined and not images:
            continue
        messages.append({"role": "user", "content": _user_content(joined, images)})

    messages.append({"role": "user", "content": _user_content(text, files)})
    return messages


def drop_oldest_round(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Drop the oldest user turn and its reply, pinning system + newest turn.

    Returns ``None`` when only the system prompt and the newest turn remain.
    The input list is never mutated.
    """
    if not messages:
        return None
    first = 1 if messages[0].get("role") == "system" else 0
    if first >= len(messages) - 1:
        return None
    trimmed = list(messages)
    trimmed.pop(first)
    if first < len(trimmed) - 1 and trimmed[first].get("role") == "assistant":
        trimmed.pop(first)
    return trimmed


def _downscaled_size(
    width: int,
    height: int,
    *,
    max_pixels: int,
    max_side: int,
) -> tuple[int, int]:
    """Choose a smaller 32-aligned size while keeping the aspect ratio."""
    if width <= max_side and height <= max_side and width * height <= max_pixels:
        return width, height
    scale = min(
        max_side / float(width),
        max_side / float(height),
        math.sqrt(max_pixels / float(width * height)),
    )
    new_width = max(IMAGE_SIZE_STEP, int(width * scale))
    new_height = max(IMAGE_SIZE_STEP, int(height * scale))
    new_width = max(IMAGE_SIZE_STEP, (new_width // IMAGE_SIZE_STEP) * IMAGE_SIZE_STEP)
    new_height = max(
        IMAGE_SIZE_STEP, (new_height // IMAGE_SIZE_STEP) * IMAGE_SIZE_STEP
    )
    # Flooring both sides usually suffices; guard rounding edge cases.
    while new_width * new_height > max_pixels and (
        new_width > IMAGE_SIZE_STEP or new_height > IMAGE_SIZE_STEP
    ):
        if new_width >= new_height and new_width > IMAGE_SIZE_STEP:
            new_width -= IMAGE_SIZE_STEP
        else:
            new_height = max(IMAGE_SIZE_STEP, new_height - IMAGE_SIZE_STEP)
    return new_width, new_height


def prepare_image(
    path: str | Path,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_side: int = MAX_IMAGE_SIDE,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> PreparedImage:
    """Load, orient, flatten and downscale one local image.

    Small images are left at their original size (the processor handles the
    model's minimum grid size); oversized images are reduced proportionally.
    """
    image_path = Path(path)
    try:
        stat = image_path.stat()
    except OSError as exc:
        raise ImageInputError(
            f"图片文件不存在或已被清理：{image_path.name or str(path)}"
        ) from exc
    if not image_path.is_file():
        raise ImageInputError(f"不是有效的图片文件：{image_path.name or str(path)}")
    if stat.st_size <= 0:
        raise ImageInputError(f"图片“{image_path.name}”是空文件，请重新选择。")
    if stat.st_size > max_bytes:
        raise ImageInputError(
            f"图片“{image_path.name}”超过 {max_bytes // (1024 * 1024)} MB 大小限制，"
            "请压缩后重试。"
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(image_path) as opened:
                image_format = (opened.format or "").upper()
                if image_format not in ALLOWED_IMAGE_FORMATS:
                    raise ImageInputError(
                        "仅支持 JPEG、PNG、WebP、BMP、GIF 图片；"
                        f"无法使用“{image_path.name}”。"
                    )
                if opened.width * opened.height > MAX_SOURCE_PIXELS:
                    raise ImageInputError(
                        f"图片“{image_path.name}”尺寸过大，请缩小到 "
                        f"{MAX_SOURCE_PIXELS // 1_000_000} 百万像素以内后重试。"
                    )
                try:
                    opened.seek(0)
                except (AttributeError, EOFError):
                    pass
                oriented = ImageOps.exif_transpose(opened)
                source_width, source_height = oriented.width, oriented.height
                has_alpha = oriented.mode in ("RGBA", "LA") or (
                    oriented.mode == "P" and "transparency" in oriented.info
                )
                if has_alpha:
                    rgba = oriented.convert("RGBA")
                    background = Image.new("RGB", rgba.size, (255, 255, 255))
                    background.paste(rgba, mask=rgba.getchannel("A"))
                    image = background
                else:
                    image = oriented.convert("RGB")

                new_width, new_height = _downscaled_size(
                    image.width,
                    image.height,
                    max_pixels=max_pixels,
                    max_side=max_side,
                )
                if (new_width, new_height) != image.size:
                    image = image.resize(
                        (new_width, new_height), Image.Resampling.LANCZOS
                    )
                image.load()
    except ImageInputError:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ) as exc:
        raise ImageInputError(
            f"无法读取图片“{image_path.name}”：文件可能损坏或格式不受支持。"
        ) from exc

    return PreparedImage(
        image=image,
        source_width=source_width,
        source_height=source_height,
    )


def materialize_processor_messages(
    messages: list[dict[str, Any]],
    cache: dict[str, PreparedImage] | None = None,
) -> list[dict[str, Any]]:
    """Convert path-based user parts into PIL images for ``apply_chat_template``.

    A missing or unreadable *historical* image causes that old turn to be
    dropped (its temporary upload may have been cleaned). A problem in the
    newest message is raised so the user gets a clear error instead of a
    silently edited question.
    """
    if cache is None:
        cache = {}
    result: list[dict[str, Any]] = []
    index = 0
    last_index = len(messages) - 1
    while index < len(messages):
        message = messages[index]
        role = message.get("role")
        content = message.get("content")
        if role != "user" or not isinstance(content, list):
            result.append(message)
            index += 1
            continue

        images: list[Image.Image] = []
        texts: list[str] = []
        failed = False
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "image":
                path = part.get("path")
                try:
                    prepared = cache.get(str(path))
                    if prepared is None:
                        prepared = prepare_image(path)
                        cache[str(path)] = prepared
                    images.append(prepared.image)
                except ImageInputError:
                    if index == last_index:
                        raise
                    failed = True
                    break
            elif kind == "text":
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())

        if failed:
            # Drop the old user turn plus the assistant reply that follows it.
            index += 1
            if index <= last_index and messages[index].get("role") == "assistant":
                index += 1
            continue

        converted: list[dict[str, Any]] = []
        for image in images:
            converted.append({"type": "image", "image": image})
        joined = "\n".join(texts).strip()
        if joined:
            converted.append({"type": "text", "text": joined})
        if converted:
            result.append({"role": "user", "content": converted})
        index += 1
    return result
