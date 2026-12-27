"""对照组：同一个本地模型，不给工具、只给表头和 3 行预览，直接回答同样的问题。"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .evaluate import QUESTIONS

BASELINE_SYSTEM = (
    "你是一个数据分析助手。请直接根据提供的数据表信息回答用户问题，只输出简洁的中文回答，不要反问，不要输出 JSON。"
)


def build_baseline_messages(df: pd.DataFrame, question: str) -> list[dict[str, str]]:
    preview = df.head(3).to_string(index=False)
    columns = list(df.columns)
    dtypes = {col: str(df[col].dtype) for col in columns}
    content = (
        f"数据表共有 {len(df)} 行、{len(columns)} 列。\n"
        f"列名：{columns}\n"
        f"字段类型：{json.dumps(dtypes, ensure_ascii=False)}\n"
        "前 3 行样例：\n"
        f"{preview}\n\n"
        f"用户问题：{question}"
    )
    return [
        {"role": "system", "content": BASELINE_SYSTEM},
        {"role": "user", "content": content},
    ]


def run_baseline(policy: Any, df: pd.DataFrame, questions: list[dict[str, str]] | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for q in questions or QUESTIONS:
        messages = build_baseline_messages(df, q["question"])
        gen = policy.generate(messages, max_new_tokens=180)
        results.append(
            {
                "question_id": q["id"],
                "question": q["question"],
                "answer": gen.text.strip(),
                "seconds": gen.seconds,
                "total_seconds": gen.seconds,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "greedy": True,
            }
        )
    return results
