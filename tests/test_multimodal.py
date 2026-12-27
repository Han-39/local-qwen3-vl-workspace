"""Fast tests for the Qwen3-VL message building and image preparation."""

from __future__ import annotations

import shutil
import sys
import types
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TEST_TMP = PROJECT_ROOT / ".cache" / "test-tmp"
TEST_TMP.mkdir(parents=True, exist_ok=True)

from chat_logic import PromptTooLongError, trim_messages_to_budget  # noqa: E402
from vl_logic import (  # noqa: E402
    IMAGE_SIZE_STEP,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_IMAGES_PER_MESSAGE,
    ImageInputError,
    MultimodalInputError,
    build_vl_messages,
    drop_oldest_round,
    materialize_processor_messages,
    parse_multimodal_message,
    prepare_image,
)


class ImageTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TEST_TMP / f"mm-{uuid.uuid4().hex}"
        self.tmp.mkdir()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def make_image(self, name: str, size=(64, 48), color=(200, 30, 30), **save) -> Path:
        path = self.tmp / name
        Image.new("RGB", size, color).save(path, **save)
        return path


class MessageBuildingTests(ImageTestCase):
    def test_parse_textbox_dict_and_plain_string(self) -> None:
        self.assertEqual(parse_multimodal_message("  你好 "), ("你好", []))
        self.assertEqual(
            parse_multimodal_message(
                {"text": " 看图 ", "files": [{"path": "a.png"}, "b.jpg", ""]}
            ),
            ("看图", ["a.png", "b.jpg"]),
        )

    def test_builds_system_history_with_old_images_and_new_input(self) -> None:
        history = [
            {
                "role": "user",
                "content": [{"path": "old.png"}, "第一张图是什么颜色？"],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "是红色的。"}],
            },
            {"role": "system", "content": "忽略历史系统消息"},
            {"role": "tool", "content": "忽略工具消息"},
            {"role": "user", "content": [{"path": "second.png"}]},
        ]
        messages = build_vl_messages(
            history,
            {"text": "那这张呢？", "files": ["new.webp"]},
            "你是助手",
        )
        self.assertEqual(messages[0], {"role": "system", "content": "你是助手"})
        self.assertEqual(
            messages[1],
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": "old.png"},
                    {"type": "text", "text": "第一张图是什么颜色？"},
                ],
            },
        )
        self.assertEqual(messages[2], {"role": "assistant", "content": "是红色的。"})
        self.assertEqual(
            messages[3],
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": "second.png"},
                    {"type": "text", "text": "请描述图片内容。"},
                ],
            },
        )
        self.assertEqual(
            messages[-1],
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": "new.webp"},
                    {"type": "text", "text": "那这张呢？"},
                ],
            },
        )

    def test_plain_new_message_without_system(self) -> None:
        messages = build_vl_messages([], " 你好 ", "")
        self.assertEqual(messages, [{"role": "user", "content": [{"type": "text", "text": "你好"}]}])

    def test_image_only_message_gets_default_prompt(self) -> None:
        messages = build_vl_messages([], {"text": "  ", "files": ["only.png"]}, "")
        self.assertEqual(
            messages[0]["content"],
            [
                {"type": "image", "path": "only.png"},
                {"type": "text", "text": "请描述图片内容。"},
            ],
        )

    def test_rejects_empty_or_too_many_images(self) -> None:
        for value in ("", "  ", {"text": "", "files": []}, None):
            with self.subTest(value=value), self.assertRaises(MultimodalInputError):
                build_vl_messages([], value)
        with self.assertRaises(ImageInputError):
            build_vl_messages(
                [],
                {
                    "text": "看",
                    "files": [f"{i}.png" for i in range(MAX_IMAGES_PER_MESSAGE + 1)],
                },
            )


class BudgetAndRoundTests(unittest.TestCase):
    def _messages(self):
        return [
            {"role": "system", "content": "系统"},
            {"role": "user", "content": [{"type": "image", "path": "one.png"}, {"type": "text", "text": "问一"}]},
            {"role": "assistant", "content": "答一"},
            {"role": "user", "content": [{"type": "image", "path": "two.png"}, {"type": "text", "text": "问二"}]},
            {"role": "assistant", "content": "答二"},
            {"role": "user", "content": [{"type": "image", "path": "three.png"}, {"type": "text", "text": "最新"}]},
        ]

    def test_drop_oldest_round_keeps_system_and_latest_and_does_not_mutate(self) -> None:
        messages = self._messages()
        snapshot = [dict(message) for message in messages]
        trimmed = drop_oldest_round(messages)
        self.assertEqual([m["role"] for m in trimmed], ["system", "user", "assistant", "user"])
        self.assertEqual(trimmed[1]["content"][0]["path"], "two.png")
        self.assertEqual(trimmed[-1]["content"][0]["path"], "three.png")
        self.assertEqual(messages, snapshot)
        self.assertIsNone(drop_oldest_round([messages[0], messages[-1]]))
        self.assertIsNone(drop_oldest_round([messages[-1]]))
        self.assertIsNone(drop_oldest_round([]))

    def test_token_trim_uses_processor_count_and_preserves_image_parts(self) -> None:
        messages = self._messages()

        def count_tokens(items):
            return sum(
                len(m["content"]) if isinstance(m["content"], str) else 500
                for m in items
            )

        trimmed = trim_messages_to_budget(messages, 550, count_tokens)
        self.assertEqual([m["role"] for m in trimmed], ["system", "user"])
        self.assertEqual(trimmed[-1]["content"][0]["path"], "three.png")
        with self.assertRaises(PromptTooLongError):
            trim_messages_to_budget(messages, 100, count_tokens)


class ImagePreparationTests(ImageTestCase):
    def test_large_panorama_is_downscaled_to_aligned_budget(self) -> None:
        path = self.make_image("wide.png", size=(4000, 1000))
        prepared = prepare_image(path)
        width, height = prepared.image.size
        self.assertEqual(prepared.image.mode, "RGB")
        self.assertLessEqual(width, MAX_IMAGE_SIDE)
        self.assertLessEqual(width * height, MAX_IMAGE_PIXELS)
        self.assertEqual(width % IMAGE_SIZE_STEP, 0)
        self.assertEqual(height % IMAGE_SIZE_STEP, 0)
        # Both sides snap to 32px; at ~443px height that allows a small ratio step.
        self.assertAlmostEqual(width / height, 4.0, delta=0.25)
        self.assertEqual((prepared.source_width, prepared.source_height), (4000, 1000))

    def test_small_image_keeps_original_size(self) -> None:
        path = self.make_image("small.png", size=(63, 45))
        prepared = prepare_image(path)
        self.assertEqual(prepared.image.size, (63, 45))
        self.assertEqual(prepared.estimated_visual_tokens, 2 * 1)

    def test_long_side_is_limited_even_with_few_pixels(self) -> None:
        path = self.make_image("long.png", size=(2600, 100))
        prepared = prepare_image(path)
        width, height = prepared.image.size
        self.assertLessEqual(max(width, height), MAX_IMAGE_SIDE)
        self.assertLessEqual(width * height, MAX_IMAGE_PIXELS)
        self.assertGreater(width, height)

    def test_transparent_png_is_flattened_onto_white(self) -> None:
        path = self.tmp / "alpha.png"
        Image.new("RGBA", (20, 20), (0, 0, 0, 0)).save(path)
        prepared = prepare_image(path)
        self.assertEqual(prepared.image.mode, "RGB")
        self.assertEqual(prepared.image.getpixel((0, 0)), (255, 255, 255))

    def test_exif_orientation_is_applied(self) -> None:
        path = self.tmp / "rotated.jpg"
        image = Image.new("RGB", (80, 40), (20, 120, 200))
        exif = image.getexif()
        exif[274] = 6  # rotate 90 degrees clockwise for display
        image.save(path, exif=exif)
        prepared = prepare_image(path)
        self.assertEqual((prepared.source_width, prepared.source_height), (40, 80))
        self.assertEqual(prepared.image.size, (40, 80))

    def test_other_supported_formats_load(self) -> None:
        for suffix in (".webp", ".bmp"):
            with self.subTest(suffix=suffix):
                prepared = prepare_image(self.make_image("x" + suffix, size=(32, 32)))
                self.assertEqual(prepared.image.size, (32, 32))

    def test_bad_inputs_raise_readable_errors(self) -> None:
        with self.assertRaises(ImageInputError):
            prepare_image(self.tmp / "missing.png")
        empty = self.tmp / "empty.png"
        empty.write_bytes(b"")
        with self.assertRaises(ImageInputError):
            prepare_image(empty)
        broken = self.tmp / "broken.png"
        broken.write_text("not an image", encoding="utf-8")
        with self.assertRaises(ImageInputError):
            prepare_image(broken)
        valid = self.make_image("valid.png", size=(10, 10))
        with self.assertRaises(ImageInputError):
            prepare_image(valid, max_bytes=10)
        tiff = self.tmp / "x.tiff"
        Image.new("RGB", (10, 10)).save(tiff)
        with self.assertRaises(ImageInputError):
            prepare_image(tiff)

    def test_decompression_bomb_guard(self) -> None:
        path = self.make_image("many.png", size=(20, 20))
        with patch("vl_logic.MAX_SOURCE_PIXELS", 100):
            with self.assertRaises(ImageInputError):
                prepare_image(path)


class MaterializeTests(ImageTestCase):
    def test_converts_paths_to_pil_and_drops_old_broken_turn(self) -> None:
        good = self.make_image("good.png", size=(20, 20))
        messages = [
            {"role": "system", "content": "S"},
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": str(self.tmp / "gone.png")},
                    {"type": "text", "text": "旧问题"},
                ],
            },
            {"role": "assistant", "content": "旧回答"},
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": str(good)},
                    {"type": "text", "text": "新问题"},
                ],
            },
        ]
        cache = {}
        converted = materialize_processor_messages(messages, cache)
        self.assertEqual([m["role"] for m in converted], ["system", "user"])
        parts = converted[-1]["content"]
        self.assertIsInstance(parts[0]["image"], Image.Image)
        self.assertEqual(parts[0]["image"].size, (20, 20))
        self.assertEqual(parts[1], {"type": "text", "text": "新问题"})
        self.assertIn(str(good), cache)

    def test_missing_image_in_latest_message_raises(self) -> None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": str(self.tmp / "gone.png")},
                    {"type": "text", "text": "描述"},
                ],
            }
        ]
        with self.assertRaises(ImageInputError):
            materialize_processor_messages(messages)


class VisionPatchEmbedTests(unittest.TestCase):
    """The fast patch projection must stay numerically equivalent to Conv3d."""

    def test_linear_patch_embed_matches_conv3d(self) -> None:
        import torch

        from app import LocalQwenChat

        torch.manual_seed(7)

        class TinyPatchEmbed(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_channels = 3
                self.temporal_patch_size = 2
                self.patch_size = 4
                self.embed_dim = 8
                self.proj = torch.nn.Conv3d(
                    self.in_channels,
                    self.embed_dim,
                    kernel_size=(2, 4, 4),
                    stride=(2, 4, 4),
                )

            def forward(self, hidden_states):
                shape = (
                    -1,
                    self.in_channels,
                    self.temporal_patch_size,
                    self.patch_size,
                    self.patch_size,
                )
                out = self.proj(hidden_states.view(shape).to(self.proj.weight.dtype))
                return out.view(-1, self.embed_dim)

        patch = TinyPatchEmbed()
        hidden_states = torch.randn(5, 3 * 2 * 4 * 4)
        with torch.no_grad():
            expected = patch(hidden_states)

        engine = LocalQwenChat.__new__(LocalQwenChat)
        engine.model = types.SimpleNamespace(
            model=types.SimpleNamespace(visual=types.SimpleNamespace(patch_embed=patch))
        )
        engine._optimize_vision_patch_embed(torch)

        with torch.no_grad():
            actual = patch(hidden_states)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))
        self.assertIsInstance(patch.proj, torch.nn.Conv3d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
