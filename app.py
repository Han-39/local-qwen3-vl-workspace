"""Local Qwen3-VL-2B-Instruct image + text chat window.

Start with ``start.bat`` or ``.venv\\Scripts\\python.exe app.py``.
All inference runs on this computer; the model is loaded from a local folder
with ``local_files_only=True`` and the web server only listens on 127.0.0.1.
"""

from __future__ import annotations

import os

# Set these before importing Gradio / Transformers so the runtime is offline
# and does not report analytics.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import queue
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Iterator

import gradio as gr

from chat_logic import (
    CONTEXT_TOKEN_LIMIT,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MAX_NEW_TOKENS_LIMIT,
    MIN_NEW_TOKENS_LIMIT,
    MODEL_NAME,
    PromptTooLongError,
    describe_generation_error,
    find_free_port,
    generation_params,
    missing_model_files,
)
from vl_logic import (
    MultimodalInputError,
    build_vl_messages,
    drop_oldest_round,
    materialize_processor_messages,
)


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = APP_DIR / "models" / MODEL_NAME
LOCAL_HOST = "127.0.0.1"
DEFAULT_PORT = 7860

_active_lock = threading.Lock()
_active_stop_event: threading.Event | None = None
_active_clear_event: threading.Event | None = None


def _cancel_active_generation() -> None:
    """Stop any active reply and tell its stream wrapper to end with a blank chat."""
    with _active_lock:
        stop_event = _active_stop_event
        clear_event = _active_clear_event
    if clear_event is not None:
        clear_event.set()
    if stop_event is not None:
        stop_event.set()


class LocalChatInterface(gr.ChatInterface):
    """ChatInterface that completes a cleared stream with an empty history.

    ChatInterface keeps the submitted history inside its streaming wrapper.
    Clearing the chatbot while a reply is streaming therefore needs one more
    empty-history yield at the *end* of that stream.  Otherwise the wrapper's
    final synchronization can restore the old hidden chat state, which would
    bring the cleared messages back on the next question.
    """

    async def _stream_fn(self, message, history, *args):
        clear_event = threading.Event()
        global _active_clear_event
        with _active_lock:
            _active_clear_event = clear_event
        try:
            async for response, updated_history, *additional in super()._stream_fn(
                message, history, *args
            ):
                # Once Clear was pressed, discard any in-flight partial output
                # instead of letting it overwrite the already-cleared chat.
                if clear_event.is_set():
                    continue
                yield response, updated_history, *additional
            if clear_event.is_set():
                yield None, [], *[gr.skip() for _ in self.additional_outputs]
        finally:
            with _active_lock:
                if _active_clear_event is clear_event:
                    _active_clear_event = None


class LocalQwenChat:
    """A small wrapper around Qwen3-VL that streams image/text replies locally."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        device_preference: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir)
        issues = missing_model_files(self.model_dir)
        if issues:
            raise FileNotFoundError(
                f"本地模型不完整：{self.model_dir}（问题：{', '.join(issues)}）"
            )

        # Heavy imports are lazy so helper tests can run without loading Torch.
        import torch
        from transformers import (
            AutoProcessor,
            Qwen3VLForConditionalGeneration,
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        self.torch = torch
        self._stopping_list_cls = StoppingCriteriaList
        self._streamer_cls = TextIteratorStreamer
        self.device_warning = ""
        self.device = self._choose_device(device_preference, torch)
        self.using_cuda = self.device.startswith("cuda")

        self.processor = AutoProcessor.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.dtype = torch.bfloat16 if self.using_cuda else torch.float32
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self._optimize_vision_patch_embed(torch)

        stop_base = StoppingCriteria

        class _EventStoppingCriteria(stop_base):  # type: ignore[misc,valid-type]
            def __init__(self, event: threading.Event) -> None:
                super().__init__()
                self.event = event

            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return bool(self.event.is_set())

        self._stopping_cls = _EventStoppingCriteria

        if self.using_cuda:
            self.device_label = (
                f"{torch.cuda.get_device_name(self.device)} · CUDA · bfloat16"
            )
        else:
            self.device_label = "CPU · float32（无 GPU 加速，回复会慢一些）"

    def _optimize_vision_patch_embed(self, torch) -> None:
        """Replace the vision tower's patch Conv3d with an equivalent linear projection.

        Qwen3-VL turns every image patch into a [2, 16, 16] Conv3d input with a kernel
        that covers the whole patch (stride == kernel size). That is exactly a per-patch
        affine projection, but cuDNN's Conv3d path for this shape can take tens of
        seconds per image on Windows/RTX laptops. Running the same weights through
        F.linear is numerically equivalent and keeps image understanding fast.
        """
        visual = getattr(getattr(self.model, "model", None), "visual", None)
        patch = getattr(visual, "patch_embed", None)
        proj = getattr(patch, "proj", None)
        if not isinstance(proj, torch.nn.Conv3d) or not hasattr(patch, "embed_dim"):
            return
        original_forward = patch.forward
        weight = proj.weight.reshape(patch.embed_dim, -1)
        bias = proj.bias
        expected = (
            patch.in_channels * patch.temporal_patch_size * patch.patch_size * patch.patch_size
        )

        def _linear_patch_embed(hidden_states):
            if hidden_states.ndim != 2 or hidden_states.shape[-1] != expected:
                return original_forward(hidden_states)
            return torch.nn.functional.linear(
                hidden_states.to(dtype=weight.dtype), weight, bias
            )

        patch.forward = _linear_patch_embed

    @staticmethod
    def _choose_device(preference: str, torch) -> str:
        pref = (preference or "auto").strip().lower()
        cuda_ok = bool(torch.cuda.is_available())

        if pref == "cpu":
            return "cpu"
        if pref in ("auto", "cuda"):
            return "cuda:0" if cuda_ok else "cpu"
        if pref.startswith("cuda:"):
            if not cuda_ok:
                return "cpu"
            try:
                index = int(pref.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(
                    f"无法识别的 QWEN_CHAT_DEVICE={preference!r}，可用 auto / cpu / cuda:0。"
                ) from exc
            if 0 <= index < torch.cuda.device_count():
                return pref
            return "cpu"
        raise ValueError(
            f"无法识别的 QWEN_CHAT_DEVICE={preference!r}，可用 auto / cpu / cuda:0。"
        )

    def _apply_chat_template(self, messages: list[dict[str, Any]]):
        """Run the real multimodal chat template (fills image placeholder tokens)."""
        return self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

    def _count_tokens(self, messages: list[dict[str, Any]]) -> int:
        inputs = self._apply_chat_template(messages)
        return int(inputs["input_ids"].shape[-1])

    def _prepare_inputs(
        self,
        message: str | dict[str, Any],
        history: list[dict] | None,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        params = generation_params(temperature, top_p, max_new_tokens)
        messages = build_vl_messages(history, message, DEFAULT_SYSTEM_PROMPT)
        image_cache: dict[str, Any] = {}
        materialized = materialize_processor_messages(messages, image_cache)
        input_budget = CONTEXT_TOKEN_LIMIT - params["max_new_tokens"]
        while True:
            inputs = self._apply_chat_template(materialized)
            input_tokens = int(inputs["input_ids"].shape[-1])
            if input_tokens <= input_budget:
                break
            trimmed = drop_oldest_round(materialized)
            if trimmed is None:
                raise PromptTooLongError(
                    f"这条消息（含图片）约占 {input_tokens} tokens，超过当前输入的 "
                    f"{input_budget} tokens 上限。请缩短问题、减少或缩小图片，"
                    "或调小“最大回复长度”后重试。"
                )
            materialized = trimmed
        inputs = {
            key: value.to(self.device) if self.torch.is_tensor(value) else value
            for key, value in inputs.items()
        }
        return inputs, params

    def stream_reply(
        self,
        message: str | dict[str, Any],
        history: list[dict] | None,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> Iterator[str]:
        """Yield cumulative reply text. Safe to stop early by closing generator."""
        try:
            inputs, params = self._prepare_inputs(
                message, history, temperature, top_p, max_new_tokens
            )
        except PromptTooLongError as exc:
            yield f"⚠️ {exc}"
            return
        except MultimodalInputError as exc:
            yield f"⚠️ {exc}"
            return
        except Exception as exc:  # invalid controls or template problem
            traceback.print_exc()
            yield "⚠️ 无法处理本次输入：" + str(exc)
            return

        stop_event = threading.Event()
        global _active_stop_event
        with _active_lock:
            _active_stop_event = stop_event
            # A Clear click can arrive while the generator is still preparing
            # its inputs.  Honour an already-raised clear flag as soon as the
            # generation worker is registered.
            if _active_clear_event is not None and _active_clear_event.is_set():
                stop_event.set()

        streamer = self._streamer_cls(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        stopping = self._stopping_list_cls([self._stopping_cls(stop_event)])

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id

        generate_kwargs = {
            **inputs,
            **params,
            "pad_token_id": pad_token_id,
            "streamer": streamer,
            "stopping_criteria": stopping,
        }
        error_holder: dict[str, BaseException] = {}

        def _worker() -> None:
            try:
                with self.torch.inference_mode():
                    self.model.generate(**generate_kwargs)
            except BaseException as exc:  # keep the UI alive on OOM etc.
                error_holder["error"] = exc
                traceback.print_exc()
            finally:
                if "error" in error_holder and self.using_cuda:
                    try:
                        self.torch.cuda.empty_cache()
                    except Exception:
                        pass
                # TextIteratorStreamer only emits its sentinel on the normal
                # success path; add one for exceptions as well so the consumer
                # can never wait forever.
                streamer.text_queue.put(streamer.stop_signal)

        thread = threading.Thread(
            target=_worker, name="qwen3-vl-generation", daemon=True
        )
        generated = ""
        try:
            thread.start()
            while True:
                if stop_event.is_set():
                    break
                try:
                    piece = streamer.text_queue.get(timeout=0.05)
                except queue.Empty:
                    if thread.is_alive():
                        continue
                    # The worker may have produced a final token just before
                    # exiting; drain it briefly, then finish.
                    try:
                        piece = streamer.text_queue.get(timeout=0.2)
                    except queue.Empty:
                        break
                if piece is streamer.stop_signal:
                    break
                if piece:
                    generated += piece
                    yield generated

            thread.join(timeout=15)
            error = error_holder.get("error")
            if error is not None and not stop_event.is_set():
                note = describe_generation_error(error)
                yield (f"{generated}\n\n> ⚠️ {note}" if generated else f"⚠️ {note}")
            elif not generated.strip() and not stop_event.is_set():
                yield "（模型没有返回文字，请换个说法再试一次。）"
        finally:
            stop_event.set()
            if thread.is_alive():
                thread.join(timeout=15)
                if thread.is_alive():
                    print("[警告] 生成线程未在预期时间内停止。", flush=True)
            with _active_lock:
                if _active_stop_event is stop_event:
                    _active_stop_event = None


CSS = """
.gradio-container {
    max-width: 1060px !important;
    margin: 0 auto !important;
    padding: 28px 18px 18px !important;
    background:
        radial-gradient(circle at 12% 0%, rgba(16, 185, 129, .13), transparent 34%),
        radial-gradient(circle at 92% 8%, rgba(56, 189, 248, .10), transparent 30%),
        linear-gradient(180deg, #f7faf9 0%, #f2f6f5 100%) !important;
    color: #18342f !important;
}
.gradio-container .main {
    background: transparent !important;
}
.gradio-container h1 {
    font-size: clamp(28px, 4vw, 38px) !important;
    font-weight: 750 !important;
    letter-spacing: -.04em !important;
    color: #123b32 !important;
    margin: 0 0 10px !important;
    text-align: center !important;
}
.gradio-container h1::before {
    content: "";
    display: inline-block;
    width: 12px;
    height: 12px;
    margin-right: 12px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 0 5px rgba(16, 185, 129, .13);
    vertical-align: middle;
}
.gradio-container .prose {
    color: #42645c !important;
}
.gradio-container > .main > .wrap > .prose,
.gradio-container .prose:has(strong)  {
    text-align: center;
}
.gradio-container .prose strong { color: #0f766e; font-weight: 650; }
.gradio-container .prose code {
    background: rgba(15, 118, 110, .08) !important;
    border: 1px solid rgba(15, 118, 110, .10);
    color: #0f5f56 !important;
    border-radius: 999px !important;
    padding: 2px 9px !important;
    font-family: inherit !important;
    font-size: .92em !important;
}
#qwen-chatbot {
    border: 1px solid rgba(15, 118, 110, .12) !important;
    border-radius: 24px !important;
    background: rgba(255, 255, 255, .86) !important;
    box-shadow: 0 18px 45px -24px rgba(15, 60, 52, .30), 0 2px 8px rgba(15, 60, 52, .04) !important;
    backdrop-filter: blur(10px);
    overflow: hidden;
}
#qwen-chatbot .message {
    border-radius: 18px !important;
    line-height: 1.72 !important;
    font-size: 15px !important;
}
#qwen-chatbot .message.user {
    background: linear-gradient(135deg, #0f8a73, #0e7490) !important;
    color: #fff !important;
    border: none !important;
}
#qwen-chatbot .message.bot {
    background: #f4f8f6 !important;
    color: #18342f !important;
    border: 1px solid rgba(15, 118, 110, .08) !important;
}
#qwen-input {
    border-radius: 22px !important;
    border: 1px solid rgba(15, 118, 110, .16) !important;
    background: rgba(255, 255, 255, .92) !important;
    box-shadow: 0 12px 30px -20px rgba(15, 60, 52, .35) !important;
    padding: 6px 8px !important;
}
#qwen-input textarea {
    border-radius: 16px !important;
    background: transparent !important;
    color: #18342f !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
}
#qwen-input button.primary {
    border-radius: 14px !important;
    font-weight: 650 !important;
    background: linear-gradient(135deg, #0f8a73, #0e7490) !important;
    border: none !important;
    color: white !important;
    box-shadow: 0 8px 18px -8px rgba(14, 116, 144, .55) !important;
}
.gradio-container .examples {
    gap: 8px !important;
}
.gradio-container .example {
    border-radius: 999px !important;
    border: 1px solid rgba(15, 118, 110, .13) !important;
    background: rgba(255, 255, 255, .72) !important;
    color: #295b52 !important;
    font-size: 13px !important;
    box-shadow: none !important;
}
.gradio-container .example:hover {
    border-color: rgba(15, 118, 110, .35) !important;
    background: #fff !important;
}
.gradio-container .accordion {
    border-radius: 16px !important;
    border-color: rgba(15, 118, 110, .10) !important;
    background: rgba(255, 255, 255, .55) !important;
}
.gradio-container footer {
    display: none !important;
}
@media (max-width: 640px) {
    .gradio-container { padding: 16px 8px 8px !important; }
    .gradio-container h1 { font-size: 26px !important; }
    #qwen-chatbot { border-radius: 18px !important; }
}
"""


def build_theme() -> gr.Theme:
    return gr.themes.Base(
        primary_hue="teal",
        secondary_hue="emerald",
        neutral_hue="slate",
        radius_size=gr.themes.sizes.radius_lg,
        font=[
            "Microsoft YaHei UI",
            "Microsoft YaHei",
            "PingFang SC",
            "Segoe UI",
            "system-ui",
            "sans-serif",
        ],
        font_mono=["Cascadia Mono", "Consolas", "ui-monospace", "monospace"],
    ).set(
        body_background_fill="#f5f8f7",
        body_background_fill_dark="#f5f8f7",
        body_text_color="#18342f",
        body_text_color_dark="#18342f",
        body_text_color_subdued="#5a756f",
        body_text_color_subdued_dark="#5a756f",
        block_background_fill="rgba(255,255,255,.80)",
        block_background_fill_dark="rgba(255,255,255,.80)",
        block_border_color="rgba(15,118,110,.12)",
        block_border_color_dark="rgba(15,118,110,.12)",
        block_shadow="none",
        block_shadow_dark="none",
        input_background_fill="#ffffff",
        input_background_fill_focus="#ffffff",
        input_border_color_focus="#0f8a73",
        button_primary_background_fill="#0f8a73",
        button_primary_background_fill_hover="#0d7663",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="rgba(255,255,255,.85)",
        button_secondary_background_fill_hover="#ffffff",
    )


def create_demo(engine: LocalQwenChat) -> gr.ChatInterface:
    chatbot = gr.Chatbot(
        elem_id="qwen-chatbot",
        placeholder=(
            "你好，我是本地运行的千问 3-VL 2B，可以看图聊天。\n\n"
            "输入问题，或在上方输入框上传图片（每条消息最多 3 张），再发送。"
        ),
        height=500,
        resizable=True,
        layout="bubble",
        show_label=False,
        buttons=["copy"],
        latex_delimiters=[],
    )
    textbox = gr.MultimodalTextbox(
        placeholder="输入问题，或上传图片…  Enter 发送，Shift + Enter 换行",
        show_label=False,
        lines=2,
        max_lines=7,
        sources=["upload"],
        file_types=["image"],
        file_count="multiple",
        max_plain_text_length=10000,
        autofocus=True,
        elem_id="qwen-input",
        submit_btn="发送",
        stop_btn="停止",
    )
    temperature = gr.Slider(
        minimum=0.0,
        maximum=1.5,
        value=DEFAULT_TEMPERATURE,
        step=0.05,
        label="温度",
        info="越高越有创意，越低越稳定；0 表示每次输出固定。",
    )
    top_p = gr.Slider(
        minimum=0.1,
        maximum=1.0,
        value=DEFAULT_TOP_P,
        step=0.05,
        label="Top-p",
        info="候选词累计概率阈值，通常与温度配合调整。",
    )
    max_new_tokens = gr.Slider(
        minimum=MIN_NEW_TOKENS_LIMIT,
        maximum=MAX_NEW_TOKENS_LIMIT,
        value=DEFAULT_MAX_NEW_TOKENS,
        step=32,
        label="最大回复长度",
        info="每条回复最多生成的 token 数，越大越可能写长，也越耗时。",
    )
    description = (
        f"● 完全本地运行　｜　`{engine.device_label}`　｜　"
        "支持图片 + 文字 · 对话不会上传云端，上传的图片仅临时保存在本机"
    )

    demo = LocalChatInterface(
        fn=engine.stream_reply,
        multimodal=True,
        chatbot=chatbot,
        textbox=textbox,
        additional_inputs=[temperature, top_p, max_new_tokens],
        additional_inputs_accordion=gr.Accordion("生成设置", open=False),
        examples=[
            [{"text": question, "files": []}]
            for question in (
                "你好，请介绍一下你自己。",
                "请用三句话解释什么是多模态大模型。",
                "帮我写一封简短的请假邮件。",
                "上传一张图片后，我可以问哪些问题？",
            )
        ],
        examples_label="试试这些问题",
        run_examples_on_click=False,
        cache_examples=False,
        title="千问 3-VL 2B · 本地多模态对话",
        description=description,
        flagging_mode="never",
        analytics_enabled=False,
        show_progress="minimal",
        fill_height=True,
        fill_width=True,
        autofocus=True,
        autoscroll=True,
        concurrency_limit=1,
    )

    # ChatInterface clears its messages internally but does not cancel an
    # in-flight generator.  Signal the active stream to stop here; its wrapper
    # (LocalChatInterface above) then finishes with an empty history so neither
    # visible messages nor hidden conversation state can come back.
    with demo:
        demo.chatbot.clear(
            _cancel_active_generation,
            None,
            None,
            queue=False,
            api_visibility="undocumented",
        )
    return demo


def _read_port() -> int:
    raw = os.getenv("QWEN_CHAT_PORT", str(DEFAULT_PORT)).strip()
    try:
        port = int(raw)
        if 1024 <= port <= 65535:
            return port
    except ValueError:
        pass
    print(f"[提示] QWEN_CHAT_PORT={raw!r} 无效，改用默认端口 {DEFAULT_PORT}。", flush=True)
    return DEFAULT_PORT


def _read_open_browser() -> bool:
    return os.getenv("QWEN_CHAT_INBROWSER", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def main() -> int:
    print("=" * 64, flush=True)
    print("千问 3-VL 2B 本地对话  ·  Qwen3-VL-2B-Instruct", flush=True)
    print("=" * 64, flush=True)

    model_dir_raw = os.getenv("QWEN_CHAT_MODEL_DIR", "").strip()
    model_dir = Path(model_dir_raw) if model_dir_raw else DEFAULT_MODEL_DIR
    if not model_dir.is_absolute():
        model_dir = APP_DIR / model_dir

    issues = missing_model_files(model_dir)
    if issues:
        print("\n[错误] 没有找到完整的本地模型。", flush=True)
        print(f"模型位置：{model_dir}", flush=True)
        print(f"缺失或异常：{', '.join(issues)}", flush=True)
        print("请先双击 setup.bat（或运行 .venv\\Scripts\\python.exe download_model.py）补全模型后再启动。", flush=True)
        return 2

    print("正在从本地加载模型，首次加载通常需要几秒钟…", flush=True)
    try:
        engine = LocalQwenChat(
            model_dir=model_dir,
            device_preference=os.getenv("QWEN_CHAT_DEVICE", "auto"),
        )
    except Exception as exc:
        traceback.print_exc()
        print(f"\n[错误] 模型加载失败：{type(exc).__name__}: {exc}", flush=True)
        print("请查看上方日志；若提示缺少依赖，请重新运行 setup.bat。", flush=True)
        return 1

    print(f"模型位置：{model_dir}", flush=True)
    print(f"运行设备：{engine.device_label}", flush=True)

    preferred_port = _read_port()
    try:
        port = find_free_port(LOCAL_HOST, preferred_port)
    except OSError as exc:
        print(f"[错误] {exc}", flush=True)
        return 1
    if port != preferred_port:
        print(f"[提示] 端口 {preferred_port} 已被占用，自动改用 {port}。", flush=True)

    try:
        demo = create_demo(engine)
    except Exception:
        traceback.print_exc()
        print("[错误] 创建聊天界面失败，请查看上方日志。", flush=True)
        return 1

    print(f"聊天窗口地址：http://{LOCAL_HOST}:{port}", flush=True)
    print("只监听本机。停止服务：在此窗口按 Ctrl+C，或直接关闭窗口。", flush=True)
    print("-" * 64, flush=True)
    try:
        demo.launch(
            server_name=LOCAL_HOST,
            server_port=port,
            inbrowser=_read_open_browser(),
            share=False,
            theme=build_theme(),
            css=CSS,
            quiet=False,
            show_error=True,
        )
    except KeyboardInterrupt:
        print("\n已停止本地聊天服务。", flush=True)
    except OSError as exc:
        traceback.print_exc()
        print(f"\n[错误] 无法启动服务：{exc}", flush=True)
        print("请检查端口是否被其他程序占用，或设置 QWEN_CHAT_PORT 换一个端口。", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
