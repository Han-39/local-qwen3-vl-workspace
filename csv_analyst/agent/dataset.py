"""数据集加载与校验：所有工具都作用在这一份 pandas DataFrame 上。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sales_2025.csv"

REQUIRED_COLUMNS = [
    "订单号", "日期", "地区", "销售员", "产品类别", "数量", "单价", "销售额", "利润",
]
CATEGORY_COLUMNS = ["地区", "销售员", "产品类别"]
NUMERIC_COLUMNS = ["数量", "单价", "销售额", "利润"]


def load_sales(path: str | Path | None = None) -> pd.DataFrame:
    """读取销售明细 CSV，返回强类型（日期/订单号按字符串保留）的 DataFrame。"""
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"订单号": str, "日期": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少必要列: {missing}")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["数量", "单价", "销售额", "利润"]).reset_index(drop=True)
    return df
