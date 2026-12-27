"""智能体可用的数据工具：真实在 pandas DataFrame 上执行，带参数校验与可读报错。"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

DATA_TOOLS = ("get_overview", "group_sum", "filter_preview")
ALL_TOOLS = DATA_TOOLS + ("final_answer",)

# 工具名容错映射（统一成小写、去掉空格/连字符后的形式 -> 规范工具名）
_TOOL_ALIASES = {
    "getoverview": "get_overview",
    "overview": "get_overview",
    "describe": "get_overview",
    "groupsum": "group_sum",
    "groupby": "group_sum",
    "group": "group_sum",
    "aggregate": "group_sum",
    "agg": "group_sum",
    "filterpreview": "filter_preview",
    "filter": "filter_preview",
    "preview": "filter_preview",
    "finalanswer": "final_answer",
    "answer": "final_answer",
    "finish": "final_answer",
    "done": "final_answer",
}

GROUP_BY_VALUES = ("地区", "销售员", "产品类别")
METRIC_VALUES = ("销售额", "利润", "数量")

_GROUP_BY_ALIASES = {
    "区域": "地区", "大区": "地区", "region": "地区", "地区": "地区",
    "销售人员": "销售员", "销售": "销售员", "业务员": "销售员", "人员": "销售员",
    "salesperson": "销售员", "销售员": "销售员",
    "品类": "产品类别", "产品": "产品类别", "类别": "产品类别", "商品类别": "产品类别",
    "category": "产品类别", "产品类别": "产品类别",
}
_METRIC_ALIASES = {
    "销售额": "销售额", "销售总额": "销售额", "总销售额": "销售额", "销售金额": "销售额",
    "营收": "销售额", "收入": "销售额", "revenue": "销售额", "sales": "销售额",
    "利润": "利润", "总利润": "利润", "利润额": "利润", "profit": "利润",
    "数量": "数量", "销量": "数量", "销售量": "数量", "销售数量": "数量",
    "总销量": "数量", "件数": "数量", "quantity": "数量", "qty": "数量",
}
_ARG_ALIASES = {
    "group_by": {"group_by", "groupby", "group", "分组", "分组字段", "分组依据"},
    "metric": {"metric", "measure", "指标", "统计量", "统计指标", "度量"},
    "filter_column": {"filter_column", "filtercolumn", "filter_col", "筛选列", "过滤列", "筛选字段"},
    "filter_value": {"filter_value", "filtervalue", "filter_val", "筛选值", "过滤值", "筛选条件"},
    "filter": {"filter", "where", "筛选", "过滤"},
    "limit": {"limit", "top_n", "topn", "条数", "行数", "数量上限"},
}


def normalize_tool_name(name: Any) -> str:
    """将模型输出的工具名规整为规范名；无法识别时返回清理后的原名。"""
    if not isinstance(name, str):
        return str(name or "").strip()
    text = name.strip()
    key = text.lower().replace("-", "").replace(" ", "").replace("_", "")
    return _TOOL_ALIASES.get(key, text)


def _clean_number(value: float) -> int | float:
    value = float(value)
    if abs(value - round(value)) < 1e-9:
        return int(round(value))
    return round(value, 2)


def _format_share(part: float, whole: float) -> str:
    if whole == 0:
        return "0.0%"
    return f"{part / whole * 100:.1f}%"


class ToolRegistry:
    """把工具名 + 参数映射到真实的 pandas 计算。"""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.columns = list(df.columns)

    # ------------------------------------------------------------------ execute
    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        tool = normalize_tool_name(name)
        args = {} if arguments is None else arguments
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return self._error(tool, "arguments 不是合法的 JSON 对象。")
        if not isinstance(args, dict):
            return self._error(tool, "arguments 必须是 JSON 对象（键值对）。")
        if tool == "get_overview":
            return self._get_overview()
        if tool == "group_sum":
            return self._group_sum(args)
        if tool == "filter_preview":
            return self._filter_preview(args)
        return self._error(
            tool,
            f"未知工具 '{name}'。可用工具：get_overview、group_sum、filter_preview、final_answer。",
        )

    @staticmethod
    def _error(tool: str, message: str) -> dict[str, Any]:
        return {"ok": False, "tool": tool, "error": message}

    def _lookup(self, args: dict[str, Any], canonical: str) -> Any:
        aliases = _ARG_ALIASES.get(canonical, {canonical})
        for key in args:
            if isinstance(key, str) and (key in aliases or key.strip().lower() in aliases):
                return args[key]
        return None

    @staticmethod
    def _is_blank(value: Any) -> bool:
        return value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null", "无", "n/a"})

    # ---------------------------------------------------------------- overview
    def _get_overview(self) -> dict[str, Any]:
        df = self.df
        categorical: dict[str, list[str]] = {}
        for col in ("地区", "产品类别", "销售员"):
            if col in df.columns:
                categorical[col] = [str(v) for v in pd.unique(df[col].dropna())]
        missing = {col: int(df[col].isna().sum()) for col in df.columns if int(df[col].isna().sum()) > 0}
        date_range = None
        if "日期" in df.columns and len(df) > 0:
            date_range = {"最早": str(df["日期"].min()), "最晚": str(df["日期"].max())}
        sample = json.loads(df.head(3).to_json(orient="records", force_ascii=False))
        result: dict[str, Any] = {
            "ok": True,
            "tool": "get_overview",
            "rows": int(len(df)),
            "columns": self.columns,
            "groupable_columns": [c for c in GROUP_BY_VALUES if c in self.columns],
            "metric_columns": [c for c in METRIC_VALUES if c in self.columns],
            "date_range": date_range,
            "categorical_values": categorical,
            "missing_counts": missing,
            "sample_rows": sample,
        }
        return result

    # --------------------------------------------------------------- group_sum
    def _group_sum(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_group = self._lookup(args, "group_by")
        raw_metric = self._lookup(args, "metric")
        if self._is_blank(raw_group):
            return self._error("group_sum", "缺少参数 group_by，必须是 地区、销售员、产品类别 之一。")
        group_by = _GROUP_BY_ALIASES.get(str(raw_group).strip(), str(raw_group).strip())
        if group_by not in GROUP_BY_VALUES:
            return self._error(
                "group_sum",
                f"group_by 必须是 {list(GROUP_BY_VALUES)} 之一，收到 '{raw_group}'，请修正。",
            )
        if self._is_blank(raw_metric):
            return self._error("group_sum", "缺少参数 metric，必须是 销售额、利润、数量 之一。")
        metric = _METRIC_ALIASES.get(str(raw_metric).strip(), str(raw_metric).strip())
        if metric not in METRIC_VALUES:
            return self._error(
                "group_sum",
                f"metric 必须是 {list(METRIC_VALUES)} 之一，收到 '{raw_metric}'，请修正。",
            )
        if group_by not in self.df.columns or metric not in self.df.columns:
            return self._error("group_sum", f"数据中没有列 {group_by} 或 {metric}。")

        # 可选筛选：filter_column + filter_value，或 {"filter": {"column":..,"value":..}}
        raw_fc = self._lookup(args, "filter_column")
        raw_fv = self._lookup(args, "filter_value")
        raw_filter = self._lookup(args, "filter")
        if isinstance(raw_filter, dict):
            raw_fc = raw_fc if raw_fc is not None else raw_filter.get("column", raw_filter.get("列"))
            raw_fv = raw_fv if raw_fv is not None else raw_filter.get("value", raw_filter.get("值"))
        if self._is_blank(raw_fc) != self._is_blank(raw_fv):
            return self._error(
                "group_sum",
                "filter_column 与 filter_value 必须同时提供或同时省略，例如 filter_column='销售员', filter_value='张伟'。",
            )
        df = self.df
        filter_desc: dict[str, str] | None = None
        if not self._is_blank(raw_fc):
            fc = str(raw_fc).strip()
            fv = str(raw_fv).strip()
            fc = _GROUP_BY_ALIASES.get(fc, fc)
            if fc not in df.columns:
                return self._error("group_sum", f"filter_column '{fc}' 不是数据表中的列。可筛选的列有 {self.columns}。")
            mask = df[fc].astype(str).str.strip() == fv
            if not bool(mask.any()):
                options = [str(v) for v in pd.unique(df[fc].dropna())][:12]
                return self._error(
                    "group_sum",
                    f"没有 {fc} = '{fv}' 的记录。{fc} 的可选值示例：{options}。",
                )
            df = df[mask]
            filter_desc = {"column": fc, "value": fv}

        total = float(df[metric].sum())
        grouped = df.groupby(group_by, sort=False)[metric].sum().reset_index()
        grouped = grouped.sort_values([metric, group_by], ascending=[False, True], kind="mergesort")
        ranking = []
        for rank, (_, row) in enumerate(grouped.iterrows(), start=1):
            val = float(row[metric])
            ranking.append(
                {
                    "rank": rank,
                    group_by: str(row[group_by]),
                    metric: _clean_number(val),
                    "占比": _format_share(val, total),
                }
            )
        return {
            "ok": True,
            "tool": "group_sum",
            "group_by": group_by,
            "metric": metric,
            "filter": filter_desc,
            "total": _clean_number(total),
            "ranking": ranking,
        }

    # ------------------------------------------------------------ filter_preview
    def _filter_preview(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_fc = self._lookup(args, "filter_column")
        raw_fv = self._lookup(args, "filter_value")
        if self._is_blank(raw_fc) or self._is_blank(raw_fv):
            return self._error(
                "filter_preview",
                "需要同时提供 filter_column 与 filter_value，例如 filter_column='销售员', filter_value='张伟'。",
            )
        fc = str(raw_fc).strip()
        fc = _GROUP_BY_ALIASES.get(fc, fc)
        fv = str(raw_fv).strip()
        if fc not in self.df.columns:
            return self._error("filter_preview", f"filter_column '{fc}' 不是数据表中的列。列名有 {self.columns}。")
        raw_limit = self._lookup(args, "limit")
        try:
            limit = int(raw_limit) if raw_limit is not None and not self._is_blank(raw_limit) else 3
        except (TypeError, ValueError):
            return self._error("filter_preview", f"limit 必须是正整数，收到 '{raw_limit}'。")
        limit = max(1, min(limit, 10))
        mask = self.df[fc].astype(str).str.strip() == fv
        sub = self.df[mask]
        if len(sub) == 0:
            options = [str(v) for v in pd.unique(self.df[fc].dropna())][:12]
            return self._error(
                "filter_preview",
                f"没有 {fc} = '{fv}' 的记录。{fc} 的可选值示例：{options}。",
            )
        rows = json.loads(sub.head(limit).to_json(orient="records", force_ascii=False))
        return {
            "ok": True,
            "tool": "filter_preview",
            "filter": {"column": fc, "value": fv},
            "matched_rows": int(len(sub)),
            "showing": len(rows),
            "rows": rows,
        }
