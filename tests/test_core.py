"""Fast, model-free tests for the chat logic. Run with unittest."""

from __future__ import annotations

import sys
import shutil
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TEST_TMP = PROJECT_ROOT / ".cache" / "test-tmp"
TEST_TMP.mkdir(parents=True, exist_ok=True)

from chat_logic import (  # noqa: E402
    MAX_NEW_TOKENS_LIMIT,
    MIN_NEW_TOKENS_LIMIT,
    PromptTooLongError,
    describe_generation_error,
    find_free_port,
    generation_params,
    missing_model_files,
    prepare_messages,
    trim_messages_to_budget,
)


def char_count(messages: list[dict[str, str]]) -> int:
    return sum(len(message["content"]) for message in messages)


class PrepareMessagesTests(unittest.TestCase):
    def test_builds_clean_system_history_and_latest_message(self) -> None:
        history = [
            {"role": "assistant", "content": [{"type": "text", "text": "你好！"}]},
            {"role": "user", "content": "  今天天气怎么样？ "},
            {"role": "system", "content": "history 里的 system 应被忽略"},
            {"role": "user", "content": "   "},
            {"role": "tool", "content": "工具消息不进入对话"},
        ]
        messages = prepare_messages(history, "  讲个笑话 ", "你是助手")
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "你是助手"},
                {"role": "assistant", "content": "你好！"},
                {"role": "user", "content": "今天天气怎么样？"},
                {"role": "user", "content": "讲个笑话"},
            ],
        )

    def test_rejects_empty_latest_message(self) -> None:
        for value in ("", "   \n\t", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                prepare_messages([], value)  # type: ignore[arg-type]


class TrimBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.messages = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "u1" * 10},
            {"role": "assistant", "content": "a1" * 10},
            {"role": "user", "content": "u2" * 10},
            {"role": "assistant", "content": "a2" * 10},
            {"role": "user", "content": "new question"},
        ]

    def test_keeps_system_and_latest_and_drops_oldest_rounds(self) -> None:
        original = [dict(message) for message in self.messages]
        trimmed = trim_messages_to_budget(self.messages, 54, char_count)
        self.assertEqual(
            [message["content"] for message in trimmed],
            ["S", "u2" * 10, "a2" * 10, "new question"],
        )
        self.assertEqual(trimmed[0]["role"], "system")
        self.assertEqual(trimmed[-1]["content"], "new question")
        self.assertEqual(self.messages, original)  # does not mutate caller input

    def test_returns_unchanged_when_within_budget(self) -> None:
        trimmed = trim_messages_to_budget(self.messages, 1000, char_count)
        self.assertEqual(trimmed, self.messages)

    def test_raises_when_latest_question_alone_exceeds_budget(self) -> None:
        with self.assertRaises(PromptTooLongError):
            trim_messages_to_budget(self.messages, 10, char_count)

    def test_rejects_invalid_budget_or_empty_messages(self) -> None:
        with self.assertRaises(ValueError):
            trim_messages_to_budget(self.messages, 0, char_count)
        with self.assertRaises(ValueError):
            trim_messages_to_budget([], 100, char_count)


class GenerationParamsTests(unittest.TestCase):
    def test_zero_temperature_is_greedy_without_sampling_fields(self) -> None:
        params = generation_params(0, 0.9, 512)
        self.assertEqual(params["do_sample"], False)
        self.assertNotIn("temperature", params)
        self.assertNotIn("top_p", params)
        self.assertEqual(params["max_new_tokens"], 512)

    def test_positive_temperature_enables_sampling(self) -> None:
        params = generation_params(0.7, 0.9, 512)
        self.assertEqual(
            params,
            {
                "max_new_tokens": 512,
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.9,
            },
        )

    def test_clamps_out_of_range_controls(self) -> None:
        params = generation_params(999, -2, 100000)
        self.assertEqual(params["temperature"], 2.0)
        self.assertEqual(params["top_p"], 0.05)
        self.assertEqual(params["max_new_tokens"], MAX_NEW_TOKENS_LIMIT)
        params = generation_params(-1, 5, 1)
        self.assertEqual(params["do_sample"], False)
        self.assertEqual(params["max_new_tokens"], MIN_NEW_TOKENS_LIMIT)

    def test_rejects_non_numeric_and_non_finite_values(self) -> None:
        with self.assertRaises(ValueError):
            generation_params("abc", 0.9, 512)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            generation_params(float("nan"), 0.9, 512)
        with self.assertRaises(ValueError):
            generation_params(0.7, float("inf"), 512)


class PortSelectionTests(unittest.TestCase):
    def test_skips_busy_port(self) -> None:
        port = find_free_port("127.0.0.1", 7860, probe=lambda host, p: p != 7860)
        self.assertEqual(port, 7861)

    def test_returns_preferred_when_free(self) -> None:
        self.assertEqual(
            find_free_port("127.0.0.1", 7860, probe=lambda host, p: True),
            7860,
        )

    def test_raises_when_all_candidates_busy(self) -> None:
        with self.assertRaises(OSError):
            find_free_port("127.0.0.1", 7860, probe=lambda host, p: False, max_tries=3)
        with self.assertRaises(ValueError):
            find_free_port("127.0.0.1", 0)


class ModelFilesAndErrorsTests(unittest.TestCase):
    def _new_temp_dir(self) -> Path:
        path = TEST_TMP / f"case-{uuid.uuid4().hex}"
        path.mkdir()
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        return path

    def test_missing_directory_lists_all_required_files(self) -> None:
        tmp = self._new_temp_dir()
        issues = missing_model_files(tmp)
        self.assertEqual(len(issues), 10)
        self.assertIn("model.safetensors", issues)

    def test_complete_directory_passes_with_patched_threshold(self) -> None:
        from chat_logic import REQUIRED_MODEL_FILES

        tmp = self._new_temp_dir()
        with patch("chat_logic.MIN_WEIGHTS_BYTES", 4):
            for name in REQUIRED_MODEL_FILES:
                (tmp / name).write_text("data", encoding="utf-8")
            self.assertEqual(missing_model_files(tmp), [])

    def test_truncated_weights_are_reported(self) -> None:
        from chat_logic import REQUIRED_MODEL_FILES

        tmp = self._new_temp_dir()
        for name in REQUIRED_MODEL_FILES:
            (tmp / name).write_text("data", encoding="utf-8")
        issues = missing_model_files(tmp)
        self.assertEqual(len(issues), 1)
        self.assertIn("文件不完整", issues[0])

    def test_friendly_error_for_oom_and_generic_error(self) -> None:
        class OutOfMemoryError(RuntimeError):
            pass

        self.assertIn("显存或内存不足", describe_generation_error(OutOfMemoryError("x")))
        text = describe_generation_error(TimeoutError("x"))
        self.assertIn("TimeoutError", text)
        self.assertIn("终端日志", text)


class ClearDuringStreamTests(unittest.TestCase):
    def test_clear_ends_stream_with_empty_history_and_drops_stale_text(self) -> None:
        import asyncio
        import time

        import gradio as gr

        import app

        def fake_reply(message, history, temperature, top_p, max_new_tokens):
            yield "第一段"
            time.sleep(0.15)
            yield "清空后不应该出现的旧内容"

        async def collect() -> list[tuple]:
            demo = app.LocalChatInterface(
                fn=fake_reply,
                chatbot=gr.Chatbot(),
                textbox=gr.Textbox(),
                additional_inputs=[gr.Slider(), gr.Slider(), gr.Slider()],
                analytics_enabled=False,
            )
            chunks = []
            async for chunk in demo._stream_fn("测试问题", [], 0.7, 0.9, 64):
                chunks.append(chunk)
                if len(chunks) == 1:
                    # What the chatbot's extra clear handler runs in the UI.
                    app._cancel_active_generation()
            return chunks

        chunks = asyncio.run(collect())
        self.assertEqual(chunks[0][0], "第一段")
        self.assertTrue(all("旧内容" not in str(item[0]) for item in chunks[1:]))
        self.assertEqual(chunks[-1][0], None)
        self.assertEqual(chunks[-1][1], [])
        self.assertIsNone(app._active_stop_event)
        self.assertIsNone(app._active_clear_event)


if __name__ == "__main__":
    unittest.main(verbosity=2)
