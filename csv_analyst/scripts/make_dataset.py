"""生成可复现的合成销售明细数据 data/sales_2025.csv。

用法：
    python csv_analyst/scripts/make_dataset.py
固定随机种子与规则，重复运行得到逐字节一致的文件。
数据为演示用合成数据，不代表任何真实业务。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "data" / "sales_2025.csv"
SEED = 20250630
N_ORDERS = 240

# 销售员 -> 所属地区（每个地区两人）
SALES_BY_REGION: dict[str, list[str]] = {
    "华东": ["张伟", "王芳"],
    "华北": ["李娜", "刘洋"],
    "华南": ["陈静", "杨帆"],
    "西南": ["赵磊", "周敏"],
}
# 同一地区内两位销售员的相对业绩权重
SALESPERSON_WEIGHT = {
    "张伟": 3.6, "王芳": 2.0,
    "李娜": 2.6, "刘洋": 1.5,
    "陈静": 2.2, "杨帆": 1.5,
    "赵磊": 1.8, "周敏": 1.2,
}

# 产品大类：单价区间（元）、利润区间、销量区间（件）、类别基准热度
CATEGORY_SPEC = {
    "手机": {"price": (3299, 5999), "margin": (0.08, 0.15), "qty": (6, 22), "weight": 0.30},
    "笔记本电脑": {"price": (4599, 8999), "margin": (0.07, 0.13), "qty": (2, 9), "weight": 0.24},
    "平板": {"price": (1899, 3599), "margin": (0.10, 0.18), "qty": (5, 18), "weight": 0.20},
    "配件": {"price": (89, 499), "margin": (0.20, 0.34), "qty": (20, 70), "weight": 0.26},
}
# 张伟（目标销售冠军）的类别偏好：更偏手机
SALES_CATEGORY_WEIGHT = {
    "张伟": {"手机": 0.56, "笔记本电脑": 0.18, "平板": 0.16, "配件": 0.10},
    "王芳": {"手机": 0.40, "笔记本电脑": 0.30, "平板": 0.22, "配件": 0.08},
}


def _weighted_choice(rng: np.random.Generator, options: list[str], weights: list[float]) -> str:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return options[int(rng.choice(len(options), p=w))]


def make_dataframe(seed: int = SEED, n_orders: int = N_ORDERS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 地区热度不均：华东最大
    region_names = list(SALES_BY_REGION.keys())
    region_weights = np.array([0.36, 0.25, 0.24, 0.15])
    region_weights = region_weights / region_weights.sum()

    categories = list(CATEGORY_SPEC.keys())
    rows: list[dict[str, object]] = []

    for i in range(n_orders):
        region = _weighted_choice(rng, region_names, list(region_weights))
        sales_people = SALES_BY_REGION[region]
        person = _weighted_choice(
            rng, sales_people, [SALESPERSON_WEIGHT[p] for p in sales_people]
        )

        cat_weights = [
            SALES_CATEGORY_WEIGHT.get(person, {}).get(c, CATEGORY_SPEC[c]["weight"])
            for c in categories
        ]
        category = _weighted_choice(rng, categories, cat_weights)
        spec = CATEGORY_SPEC[category]

        # 单价随类别区间均匀波动，再取整到十元
        price = float(rng.integers(spec["price"][0], spec["price"][1] + 1))
        price = round(price / 10) * 10
        qty = int(rng.integers(spec["qty"][0], spec["qty"][1] + 1))
        revenue = round(qty * price, 2)
        margin = float(rng.uniform(*spec["margin"]))
        profit = round(revenue * margin, 2)

        # 日期分布在 2025-01-01 至 2025-06-30
        day_offset = int(rng.integers(0, 181))
        date = (pd.Timestamp("2025-01-01") + pd.Timedelta(days=day_offset)).strftime("%Y-%m-%d")

        rows.append(
            {
                "订单号": f"SO-2025-{i + 1:04d}",
                "日期": date,
                "地区": region,
                "销售员": person,
                "产品类别": category,
                "数量": qty,
                "单价": price,
                "销售额": revenue,
                "利润": profit,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["日期", "订单号"]).reset_index(drop=True)
    df["订单号"] = [f"SO-2025-{i + 1:04d}" for i in range(len(df))]
    return df


def main() -> int:
    df = make_dataframe()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig", lineterminator="\n")

    print(f"写入 {OUT_PATH}  行数={len(df)}  列={list(df.columns)}")
    print("\n各地区销售额：")
    print(df.groupby("地区")["销售额"].sum().sort_values(ascending=False).round(2).to_string())
    print("\n各产品类别销量：")
    print(df.groupby("产品类别")["数量"].sum().sort_values(ascending=False).to_string())
    print("\n各销售员销售额：")
    print(df.groupby("销售员")["销售额"].sum().sort_values(ascending=False).round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
