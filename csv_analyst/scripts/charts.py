"""用 Pillow 绘制报告图表（离线环境未安装 matplotlib，Pillow 可用且中文字体已就绪）。

所有图表都直接由真实数据 / 真实评测指标计算得到，不手工填数。
运行：python scripts/charts.py [--metrics runs/demo/metrics.json] [--out reports/charts]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "reports" / "charts"
S = 2  # 渲染倍率：逻辑坐标 1100x620 -> 实际 2200x1240，保证清晰

# 配色
BG = "#FFFFFF"
INK = "#111827"
TEXT = "#1F2937"
MUTED = "#6B7280"
GRID = "#E5E7EB"
SOFT = "#F3F6FB"
BLUE = "#2563EB"
BLUE_LIGHT = "#93C5FD"
BLUE_SOFT = "#DBEAFE"
ORANGE = "#F59E0B"
ORANGE_SOFT = "#FEF3C7"
GREEN = "#059669"
GREEN_SOFT = "#D1FAE5"
SLATE = "#94A3B8"
SLATE_SOFT = "#E2E8F0"
PURPLE = "#7C3AED"

FONT_REGULAR = Path("C:/Windows/Fonts/msyh.ttc")
FONT_BOLD = Path("C:/Windows/Fonts/msyhbd.ttc")


def _font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REGULAR
    if not path.exists():
        path = FONT_REGULAR if FONT_REGULAR.exists() else path
    return ImageFont.truetype(str(path), int(round(size * S)))


def _fmt_int(value: float) -> str:
    value = float(value)
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value)):,}"
    return f"{value:,.2f}"


def _text(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, size: float = 20, color: str = TEXT,
          bold: bool = False, anchor: str = "la") -> None:
    draw.text((xy[0] * S, xy[1] * S), text, font=_font(size, bold), fill=color, anchor=anchor)


def _rrect(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], radius: float, fill: str | None = None,
           outline: str | None = None, width: float = 1) -> None:
    x0, y0, x1, y1 = box
    if x1 - x0 < 0.5 or y1 - y0 < 0.5:
        return
    draw.rounded_rectangle((x0 * S, y0 * S, x1 * S, y1 * S), radius=max(1, int(min(radius, (x1 - x0) / 2, (y1 - y0) / 2) * S)),
                           fill=fill, outline=outline, width=max(1, int(width * S)))


def _line(draw: ImageDraw.ImageDraw, points: Iterable[tuple[float, float]], fill: str = GRID, width: float = 1.5) -> None:
    draw.line([(x * S, y * S) for x, y in points], fill=fill, width=max(1, int(width * S)), joint="curve")


def _canvas(width: int = 1100, height: int = 620, bg: str = BG) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (width * S, height * S), bg)
    return image, ImageDraw.Draw(image)


def _header(draw: ImageDraw.ImageDraw, title: str, subtitle: str = "", width: int = 1100) -> None:
    draw.rectangle((0, 0, 14 * S, 128 * S), fill=BLUE)
    _text(draw, (48, 30), title, 34, INK, bold=True)
    if subtitle:
        _text(draw, (48, 82), subtitle, 19, MUTED)
    _text(draw, (width - 48, 36), "CSV · 销售数据分析智能体", 16, MUTED, anchor="ra")


def _footer(draw: ImageDraw.ImageDraw, text: str, width: int = 1100, height: int = 620) -> None:
    _text(draw, (48, height - 32), text, 15, MUTED)


def _nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    base = 10 ** exponent
    for step in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if step * base >= value:
            return step * base
    return 10 * base


def _save(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "PNG", optimize=True)
    return path


def _hbar(path: Path, title: str, subtitle: str, labels: list[str], values: list[float],
          value_labels: list[str] | None = None, primary: str = BLUE, highlight: str = ORANGE,
          footer: str = "数据来源：sales_2025.csv（240 笔订单） · pandas 实时聚合", highlight_top: bool = True) -> Path:
    """横向条形图：适合排名展示。"""
    W, H = 1100, 620
    image, d = _canvas(W, H)
    _header(d, title, subtitle, W)
    # 右侧为数值标签留出足够空间（按实际最长标签宽度计算），避免长数字被画布裁掉
    sample_labels = value_labels or [_fmt_int(v) for v in values] or ["0"]
    value_room = max(_font(21).getlength(t) / S for t in sample_labels) + 30
    left, right, top, bottom = 230, W - 48 - value_room, 166, H - 86
    n = max(1, len(labels))
    row_h = (bottom - top) / n
    bar_h = min(64.0, row_h * 0.56)
    vmax = _nice_max(max(values) if values else 1.0)
    # 竖向网格与刻度
    ticks = 4
    for i in range(ticks + 1):
        gx = left + (right - left) * i / ticks
        _line(d, [(gx, top - 8), (gx, bottom)], GRID, 1)
        tick_val = vmax * i / ticks
        tick_text = _fmt_int(tick_val) if abs(tick_val - round(tick_val)) < 1e-6 else f"{tick_val:,.0f}"
        _text(d, (gx, top - 22), tick_text, 15, MUTED, anchor="ma")
    _line(d, [(left, bottom), (right, bottom)], "#CBD5E1", 1.5)
    for i, (label, value) in enumerate(zip(labels, values)):
        cy = top + row_h * i + row_h / 2
        color = highlight if (highlight_top and i == 0) else primary
        _text(d, (left - 20, cy), label, 22, INK, bold=True, anchor="rm")
        width = (right - left) * (float(value) / vmax)
        # 底槽与圆角数据条
        _rrect(d, (left, cy - bar_h / 2, right, cy + bar_h / 2), bar_h / 2, fill=SOFT)
        _rrect(d, (left, cy - bar_h / 2, left + width, cy + bar_h / 2), bar_h / 2, fill=color)
        text_value = value_labels[i] if value_labels else _fmt_int(value)
        _text(d, (left + width + 14, cy), text_value, 21, INK, bold=True, anchor="lm")
    _footer(d, footer, W, H)
    return _save(image, path)


def _vbar(path: Path, title: str, subtitle: str, groups: list[str], series: list[tuple[str, list[float], str]],
          value_fmt: str = "{:.1f}", footer: str = "", y_max: float | None = None, annotate_suffix: str = "",
          label_suffix: str = "") -> Path:
    """分组竖向柱状图：适合对比。"""
    W, H = 1100, 640
    image, d = _canvas(W, H)
    _header(d, title, subtitle, W)
    left, right, top, bottom = 96, W - 64, 190, H - 120
    all_values = [v for _, vals, _ in series for v in vals]
    if y_max:
        vmax, ticks = float(y_max), 4
    else:
        max_val = max(all_values + [1e-9])
        target = max_val * 1.12 / 4
        exp = 10 ** math.floor(math.log10(target))
        frac = target / exp
        step = 10 * exp
        for candidate in (1, 2, 2.5, 5, 10):
            if frac <= candidate + 1e-9:
                step = candidate * exp
                break
        vmax = step * math.ceil(max_val * 1.05 / step)
        ticks = max(1, int(round(vmax / step)))
    # 横向网格
    for i in range(ticks + 1):
        gy = bottom - (bottom - top) * i / ticks
        _line(d, [(left, gy), (right, gy)], GRID, 1)
        val = vmax * i / ticks
        text_val = _fmt_int(val)
        _text(d, (left - 14, gy), text_val, 15, MUTED, anchor="rm")
    _line(d, [(left, bottom), (right, bottom)], "#CBD5E1", 1.5)
    n_groups = max(1, len(groups))
    n_series = max(1, len(series))
    group_w = (right - left) / n_groups
    bar_gap = 14
    bar_w = min(92.0, (group_w * 0.62 - bar_gap * (n_series - 1)) / n_series)
    for gi, group in enumerate(groups):
        gx = left + group_w * (gi + 0.5)
        total_w = n_series * bar_w + (n_series - 1) * bar_gap
        start_x = gx - total_w / 2
        for si, (name, values, color) in enumerate(series):
            value = float(values[gi])
            x0 = start_x + si * (bar_w + bar_gap)
            bar_top = bottom - (bottom - top) * (value / vmax)
            _rrect(d, (x0, bar_top, x0 + bar_w, bottom), min(12, bar_w * 0.18), fill=color)
            if bottom - bar_top > 4:
                _rrect(d, (x0 + 10, bar_top + 4, x0 + bar_w - 10, bar_top + 8), 2, fill=color)
            label = value_fmt.format(value) + annotate_suffix
            _text(d, (x0 + bar_w / 2, bar_top - 10), label, 19, INK, bold=True, anchor="mb")
        _text(d, (gx, bottom + 16), group, 20, INK, bold=True, anchor="ma")
    # 图例
    lx = left
    ly = 148
    for name, _vals, color in series:
        _rrect(d, (lx, ly + 4, lx + 16, ly + 20), 4, fill=color)
        _text(d, (lx + 24, ly + 12), name, 17, TEXT, anchor="lm")
        lx += 30 + int(_font(17).getlength(name) / S) + 26
    if footer:
        _footer(d, footer, W, H)
    return _save(image, path)


# --------------------------------------------------------------------------- 业务图表
def chart_region_sales(df, out_dir: Path) -> Path:
    s = df.groupby("地区")["销售额"].sum().sort_values(ascending=False)
    total = float(s.sum())
    labels = [str(k) for k in s.index]
    values = [float(v) for v in s.values]
    value_labels = [f"{_fmt_int(v)} 元  ·  {v / total * 100:.1f}%" for v in values]
    return _hbar(
        out_dir / "01_region_sales.png",
        "哪个地区销售额最高？",
        f"2025 年上半年各地区销售额排名 · 合计 {_fmt_int(total)} 元",
        labels, values, value_labels,
        footer="数据来源：sales_2025.csv（240 笔订单） · pandas 分组求和",
    )


def chart_category_units(df, out_dir: Path) -> Path:
    s = df.groupby("产品类别")["数量"].sum().sort_values(ascending=False)
    total = float(s.sum())
    labels = [str(k) for k in s.index]
    values = [float(v) for v in s.values]
    value_labels = [f"{_fmt_int(v)} 件  ·  {v / total * 100:.1f}%" for v in values]
    return _hbar(
        out_dir / "02_category_units.png",
        "哪个产品类别销量最高？",
        f"2025 年上半年各产品类别销量（件）排名 · 合计 {_fmt_int(total)} 件",
        labels, values, value_labels,
        primary=BLUE, highlight=GREEN,
        footer="数据来源：sales_2025.csv（240 笔订单） · pandas 分组求和",
    )


def chart_salesperson_sales(df, out_dir: Path) -> Path:
    s = df.groupby("销售员")["销售额"].sum().sort_values(ascending=False)
    total = float(s.sum())
    labels = [str(k) for k in s.index]
    values = [float(v) for v in s.values]
    value_labels = [f"{_fmt_int(v)} 元  ·  {v / total * 100:.1f}%" for v in values]
    return _hbar(
        out_dir / "03_salesperson_sales.png",
        "哪位销售员销售额最高？",
        f"2025 年上半年 8 位销售员的销售额排名 · 合计 {_fmt_int(total)} 元",
        labels, values, value_labels,
        primary=BLUE, highlight=ORANGE,
        footer="数据来源：sales_2025.csv（240 笔订单） · pandas 分组求和",
    )


def chart_zhangwei_mix(df, out_dir: Path) -> Path:
    top_person = str(df.groupby("销售员")["销售额"].sum().idxmax())
    sub = df[df["销售员"] == top_person]
    s = sub.groupby("产品类别")["销售额"].sum().sort_values(ascending=False)
    total = float(s.sum())
    labels = [str(k) for k in s.index]
    values = [float(v) for v in s.values]
    value_labels = [f"{_fmt_int(v)} 元  ·  {v / total * 100:.1f}%" for v in values]
    return _hbar(
        out_dir / "04_top_salesperson_category_mix.png",
        f"{top_person}的销售额主要来自哪个产品类别？",
        f"销售额最高的销售员「{top_person}」按产品类别拆分 · 合计 {_fmt_int(total)} 元",
        labels, values, value_labels,
        primary=BLUE, highlight=PURPLE,
        footer=f"数据来源：sales_2025.csv（240 笔订单） · 筛选 销售员={top_person} 后按产品类别求和",
    )


# --------------------------------------------------------------------------- 评测图表
def chart_accuracy(metrics: dict[str, Any], out_dir: Path) -> Path:
    baseline_correct = int(metrics["baseline"]["summary"]["answer_correct"])
    agent_ans = int(metrics["agent"]["summary"]["answer_correct"])
    agent_evi = int(metrics["agent"]["summary"]["evidence_correct"])
    agent_full = int(metrics["agent"]["summary"]["fully_correct"])
    total = int(metrics["agent"]["summary"]["total_questions"])
    model_name = metrics.get("meta", {}).get("model", {}).get("label", "同一本地模型")
    groups = ["最终回答\n正确题数", "工具证据\n正确题数", "回答+证据\n均正确"]
    series = [
        ("无工具直答（基线）", [baseline_correct, 0, 0], SLATE),
        ("工具智能体（本项目）", [agent_ans, agent_evi, agent_full], BLUE),
    ]
    # 只给有意义的柱子标注：基线无证据环节，不做数值标注
    W, H = 1100, 640
    image, d = _canvas(W, H)
    _header(d, "有无工具，差别有多大？", f"同一本地模型 {model_name}，同样 3 道数据问题，按确定性规则判分", W)
    left, right, top, bottom = 96, W - 64, 200, H - 130
    vmax = float(max(1, math.ceil(total * 1.25))) if total else 4.0
    ticks = int(vmax) if vmax <= 5 else 4
    for i in range(ticks + 1):
        gy = bottom - (bottom - top) * i / ticks
        _line(d, [(left, gy), (right, gy)], GRID, 1)
        _text(d, (left - 14, gy), f"{vmax * i / ticks:.0f}", 15, MUTED, anchor="rm")
    _line(d, [(left, bottom), (right, bottom)], "#CBD5E1", 1.5)
    group_w = (right - left) / len(groups)
    bar_w = 104
    bar_gap = 26
    for gi, group in enumerate(groups):
        gx = left + group_w * (gi + 0.5)
        total_w = len(series) * bar_w + (len(series) - 1) * bar_gap
        start_x = gx - total_w / 2
        for si, (name, values, color) in enumerate(series):
            value = float(values[gi])
            x0 = start_x + si * (bar_w + bar_gap)
            bar_top = bottom - (bottom - top) * (value / vmax)
            _rrect(d, (x0, bar_top, x0 + bar_w, bottom), 12, fill=color)
            if si == 0 and gi > 0:
                _text(d, (x0 + bar_w / 2, bottom - 16), "不适用", 18, MUTED, anchor="mm")
            elif gi == 0 or si == 1:
                _text(d, (x0 + bar_w / 2, bar_top - 12), f"{int(round(value))} / {total}", 22, INK, bold=True, anchor="mb")
            else:
                _text(d, (x0 + bar_w / 2, bar_top - 12), f"{int(round(value))} / {total}", 22, MUTED, bold=False, anchor="mb")
        for line_idx, line in enumerate(group.split("\n")):
            _text(d, (gx, bottom + 18 + line_idx * 28), line, 21, INK, bold=True, anchor="ma")
    lx, ly = left, 148
    for name, _vals, color in series:
        _rrect(d, (lx, ly + 4, lx + 16, ly + 20), 4, fill=color)
        _text(d, (lx + 24, ly + 12), name, 17, TEXT, anchor="lm")
        lx += 30 + int(_font(17).getlength(name) / S) + 34
    _footer(d, "判分规则见 agent/evaluate.py：最终回答需包含正确实体与数值（金额容差 1%，数量容差 0.5%）；证据需来自成功的 group_sum 真实观测。", W, H)
    return _save(image, out_dir / "05_accuracy_compare.png")


def chart_time(metrics: dict[str, Any], out_dir: Path) -> Path:
    agent_details = {d["question_id"]: d for d in metrics["agent"]["details"]}
    base_details = {d["question_id"]: d for d in metrics["baseline"]["details"]}
    qids = sorted(agent_details)
    short_names = {
        "q1": "q1 · 地区销售额",
        "q2": "q2 · 类别销量",
        "q3": "q3 · 销售员与主要类别",
    }
    groups = [short_names.get(qid, qid) for qid in qids]
    base_vals = [float(base_details[qid]["total_seconds"]) for qid in qids]
    agent_vals = [float(agent_details[qid]["total_seconds"]) for qid in qids]
    return _vbar(
        out_dir / "06_time_compare.png",
        "每题耗时：工具智能体 vs 无工具直答",
        "同一本地模型、同一块 GPU、贪心解码；智能体耗时包含多轮 LLM 调用、JSON 解析与工具执行",
        groups,
        [("无工具直答（基线）", base_vals, SLATE), ("工具智能体（本项目）", agent_vals, BLUE)],
        value_fmt="{:.2f}", annotate_suffix=" s",
        footer="注：耗时来自本机真实运行记录，受 GPU 型号、温度与后台负载影响，仅作本次演示的参考。",
    )


# --------------------------------------------------------------------------- 智能体闭环示意图
def chart_agent_loop(out_dir: Path, model_label: str = "Qwen3-VL-2B-Instruct") -> Path:
    W, H = 1240, 620
    image, d = _canvas(W, H, SOFT)
    _text(d, (64, 42), "CSV 数据分析智能体：一轮一轮地“想 → 调工具 → 看结果”", 34, INK, bold=True)
    _text(d, (64, 94), f"本地 {model_label}（纯文本模式）作为决策大脑 · pandas 负责真实计算 · 贪心解码、可离线复现", 19, MUTED)

    cards = [
        ("① 用户问题", "销售额最高的地区？\n它的总销售额是多少？", BLUE_SOFT, BLUE),
        ("② 本地 LLM 策略", "读取问题 + 表结构\n+ 历史观测，选下一步", GREEN_SOFT, GREEN),
        ("③ JSON 动作", '{"tool": "group_sum",\n "arguments": {...}}', ORANGE_SOFT, ORANGE),
        ("④ pandas 工具", "分组、筛选、汇总\n（数值型：金额/利润/数量）", "#EDE9FE", PURPLE),
        ("⑤ 真实观测", '{"ok": true,\n "ranking": [...]}', "#E0F2FE", "#0284C7"),
    ]
    card_w, card_h, gap = 196, 160, 46
    top = 170
    x0 = 60
    for i, (title, body, fill, accent) in enumerate(cards):
        x = x0 + i * (card_w + gap)
        # 阴影 + 卡片
        _rrect(d, (x + 3, top + 5, x + card_w + 3, top + card_h + 5), 18, fill="#E2E8F0")
        _rrect(d, (x, top, x + card_w, top + card_h), 18, fill="#FFFFFF", outline="#E5E7EB", width=1.2)
        _rrect(d, (x, top, x + card_w, top + 44), 18, fill=accent)
        # 仅顶部圆角：覆盖下半圆角
        d.rectangle(((x) * S, (top + 24) * S, (x + card_w) * S, (top + 44) * S), fill=accent)
        _text(d, (x + 16, top + 10), title, 20, "#FFFFFF", bold=True)
        for li, line_text in enumerate(body.split("\n")):
            _text(d, (x + 16, top + 66 + li * 34), line_text, 16.5, TEXT)
        if i < len(cards) - 1:
            ax0 = x + card_w + 6
            ax1 = x + card_w + gap - 8
            ay = top + card_h / 2
            _line(d, [(ax0, ay), (ax1, ay)], "#64748B", 3)
            d.polygon([((ax1 - 2) * S, ay * S), ((ax1 - 14) * S, (ay - 9) * S), ((ax1 - 14) * S, (ay + 9) * S)], fill="#64748B")
    # 回环箭头：⑤ 观测回到 ② LLM（走卡片下方的蓝色回路）
    x2 = x0 + 1 * (card_w + gap) + card_w / 2
    x3 = x0 + 2 * (card_w + gap) + card_w / 2
    x5 = x0 + 4 * (card_w + gap) + card_w / 2
    y_loop = top + card_h + 100
    card_bottom = top + card_h
    _line(d, [(x5, card_bottom + 6), (x5, y_loop), (x2, y_loop), (x2, card_bottom + 16)], BLUE, 3)
    d.polygon([(x2 * S, (card_bottom + 8) * S), ((x2 - 9) * S, (card_bottom + 23) * S), ((x2 + 9) * S, (card_bottom + 23) * S)], fill=BLUE)
    label = "工具结果回填 → 下一轮决策（最多 8 轮）"
    label_w = _font(19).getlength(label) / S
    chip_cx = (x3 + x5) / 2
    _rrect(d, (chip_cx - label_w / 2 - 22, y_loop - 18, chip_cx + label_w / 2 + 22, y_loop + 18), 18, fill=BLUE_SOFT)
    _text(d, (chip_cx, y_loop), label, 19, BLUE, bold=True, anchor="mm")
    # 终止分支：③ 的动作是 final_answer 时直接输出（绿色竖线，位于回路芯片左侧，不重叠）
    y_final = 506
    box_w = 300
    bx0, bx1 = x3 - box_w / 2, x3 + box_w / 2
    _line(d, [(x3, card_bottom + 6), (x3, y_final - 10)], GREEN, 2.5)
    d.polygon([(x3 * S, (y_final - 2) * S), ((x3 - 9) * S, (y_final - 17) * S), ((x3 + 9) * S, (y_final - 17) * S)], fill=GREEN)
    _text(d, (x3 + 16, card_bottom + 34), "信息足够 → 调用 final_answer 结束", 17, GREEN, bold=True, anchor="lm")
    _rrect(d, (bx0 + 3, y_final + 5, bx1 + 3, y_final + 72 + 5), 16, fill="#E2E8F0")
    _rrect(d, (bx0, y_final, bx1, y_final + 72), 16, fill=GREEN)
    _text(d, ((bx0 + bx1) / 2, y_final + 24), "final_answer → 最终回答", 19, "#FFFFFF", bold=True, anchor="mm")
    _text(d, ((bx0 + bx1) / 2, y_final + 51), "证据必须来自成功的 group_sum 真实观测", 15, "#FFFFFF", anchor="mm")
    _text(d, (64, H - 32), "评测只认真实工具观测；模型在 final_answer 里“自述的证据”不算数。", 16, MUTED)
    return _save(image, out_dir / "00_agent_loop.png")


def build_all(df, metrics: dict[str, Any], out_dir: str | Path | None = None) -> list[Path]:
    out = Path(out_dir) if out_dir else DEFAULT_CHARTS_DIR
    paths = [
        chart_agent_loop(out, metrics.get("meta", {}).get("model", {}).get("label", "Qwen3-VL-2B-Instruct")),
        chart_region_sales(df, out),
        chart_category_units(df, out),
        chart_salesperson_sales(df, out),
        chart_zhangwei_mix(df, out),
        chart_accuracy(metrics, out),
        chart_time(metrics, out),
    ]
    return paths


def main() -> None:
    import sys

    sys.path.insert(0, str(PROJECT_ROOT))
    from agent.dataset import load_sales

    parser = argparse.ArgumentParser(description="根据真实数据和评测指标绘制图表")
    parser.add_argument("--metrics", default=str(PROJECT_ROOT / "runs" / "demo" / "metrics.json"))
    parser.add_argument("--out", default=str(DEFAULT_CHARTS_DIR))
    args = parser.parse_args()
    df = load_sales()
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    for p in build_all(df, metrics, args.out):
        print("chart ->", p)


if __name__ == "__main__":
    main()
