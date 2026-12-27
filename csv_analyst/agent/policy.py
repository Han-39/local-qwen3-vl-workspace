"""本地 Qwen 策略：加载模型、生成文本，以及把模型输出解析成结构化动作。"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tools import normalize_tool_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT.parent / "models" / "Qwen2.5-0.5B-Instruct"
DEFAULT_VLM_MODEL_DIR = PROJECT_ROOT.parent / "models" / "Qwen3-VL-2B-Instruct"


# --------------------------------------------------------------------------- 解析
class ParseError(ValueError):
    """模型输出不是合法的动作 JSON。"""


@dataclass
class Action:
    thought: str
    tool: str
    arguments: dict[str, Any]
    raw: str = ""


def _iter_json_objects(text: str):
    """从任意文本中依次提取可解析的 JSON 对象（按最外层花括号配对）。"""
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for start in starts:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        obj = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        yield obj
                    break


def json_object_complete(text: str) -> bool:
    """文本中是否已经出现一个花括号配平的完整对象（忽略字符串内的括号与转义）。

    用于生成时的提前停止：模型一写完一个完整动作 JSON 就停止解码，
    既避免它在 JSON 后面继续输出多余文字，也避免长输出拖慢小模型推理。
    """
    start = text.find("{")
    if start < 0:
        return False
    depth = 0
    in_string = False
    escaped = False
    for ch in text[start:]:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


def extract_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ParseError("输出为空，没有可解析的 JSON 对象。")
    for obj in _iter_json_objects(text):
        return obj
    if "{" in text and not json_object_complete(text):
        raise ParseError(
            "输出在 JSON 对象闭合前被截断（内容过长）。请让回答更简短，evidence 只摘录关键数字，不要复制整段工具结果。"
        )
    raise ParseError("没有找到合法的 JSON 对象，请只输出一个形如 {\"thought\":...,\"tool\":...,\"arguments\":{...}} 的 JSON。")


def normalize_action(text: str) -> Action:
    obj = extract_json_object(text)
    tool_raw = obj.get("tool", obj.get("name", obj.get("action")))
    if isinstance(tool_raw, dict):  # 形如 {"function": {"name": ...}}
        tool_raw = tool_raw.get("name")
    if not isinstance(tool_raw, str) or not tool_raw.strip():
        raise ParseError("JSON 缺少非空字符串字段 tool，请只输出一个工具调用。")
    tool = normalize_tool_name(tool_raw)

    arguments: Any = obj.get("arguments", obj.get("args", obj.get("parameters", None)))
    if arguments is None:
        arguments = {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            raise ParseError("arguments 必须是 JSON 对象，而不是普通字符串。")
    if not isinstance(arguments, dict):
        raise ParseError("arguments 必须是 JSON 对象（键值对）。")

    # 容错：模型把 answer/evidence 直接放在顶层
    if tool == "final_answer" and "answer" not in arguments:
        for key in ("answer", "evidence"):
            if key in obj and key not in arguments:
                arguments[key] = obj[key]

    thought = obj.get("thought", obj.get("reason", obj.get("思考", "")))
    thought = thought if isinstance(thought, str) else ""

    if tool == "final_answer":
        answer = arguments.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ParseError("调用 final_answer 时 arguments.answer 必须是非空的中文回答字符串。")
    return Action(thought=thought.strip(), tool=tool, arguments=arguments, raw=text)


def parse_action(text: str) -> Action:
    try:
        return normalize_action(text)
    except ParseError:
        raise
    except Exception as exc:  # 防御性：任何意外都转成可反馈给模型的解析错误
        raise ParseError(f"解析动作失败: {exc}")


# --------------------------------------------------------------------------- 生成
@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


class LocalQwenPolicy:
    """离线加载本地 Qwen 模型并使用 chat template 生成。默认贪心解码，保证可复现。

    自动识别两类本地模型：
    - 纯文本因果语言模型（AutoModelForCausalLM + AutoTokenizer，例如 Qwen2.5-0.5B-Instruct）
    - 多模态架构但这里只做纯文本推理（AutoProcessor + Qwen3VLForConditionalGeneration，
      例如 Qwen3-VL-2B-Instruct，关闭 thinking、不传图片）
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str = "auto",
        max_new_tokens: int = 320,
        label: str | None = None,
    ):
        import torch

        self.torch = torch
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_VLM_MODEL_DIR
        if not self.model_dir.exists():
            raise FileNotFoundError(f"本地模型目录不存在: {self.model_dir}")
        config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        architectures = config.get("architectures") or []
        self.backend = "qwen3_vl_text" if any("Qwen3VL" in a for a in architectures) else "causal_lm"
        load_start = time.perf_counter()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        if self.backend == "qwen3_vl_text":
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
            self.tokenizer = self.processor.tokenizer
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                str(self.model_dir), dtype=dtype, local_files_only=True, low_cpu_mem_usage=True
            )
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_dir), dtype=dtype, local_files_only=True
            )
        self.model = self.model.to(device).eval()
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.load_seconds = round(time.perf_counter() - load_start, 2)
        self.label = label or self.model_dir.name
        self.max_new_tokens = max_new_tokens

    def info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "label": self.label,
            "model_dir": str(self.model_dir),
            "device": self.device,
            "load_seconds": self.load_seconds,
            "backend": self.backend,
        }
        if self.device == "cuda":
            self.torch.cuda.synchronize()
            info["gpu_peak_memory_gb"] = round(self.torch.cuda.max_memory_allocated() / 1e9, 2)
        return info

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int | None = None) -> GenerationResult:
        torch = self.torch
        max_new_tokens = int(max_new_tokens or self.max_new_tokens)
        if self.backend == "qwen3_vl_text":
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = self.processor(text=[prompt], return_tensors="pt", padding=True).to(self.device)
        else:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        from transformers import StoppingCriteria, StoppingCriteriaList

        tokenizer = self.tokenizer

        class _JsonComplete(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                new_tokens = input_ids[0][prompt_tokens:].tolist()
                return json_object_complete(tokenizer.decode(new_tokens, skip_special_tokens=True))

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "repetition_penalty": 1.05,
            "pad_token_id": self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
            "stopping_criteria": StoppingCriteriaList([_JsonComplete()]),
        }
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, **gen_kwargs)
        if self.device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        new_tokens = output[0][prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_tokens.shape[0]),
            seconds=round(seconds, 3),
        )


def strip_thinking(text: str) -> str:
    """如果未来换用会输出 <think> 段的模型，去掉思考段只保留最终内容。"""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
