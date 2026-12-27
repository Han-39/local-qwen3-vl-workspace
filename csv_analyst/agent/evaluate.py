"""评测：用独立的 pandas 代码计算标准答案，并对最终回答 / 工具证据做确定性判分。"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

QUESTIONS: list[dict[str, str]] = [
    {
        "id": "q1",
        "question": "销售额最高的地区是哪个？它的总销售额是多少？",
    },
    {
        "id": "q2",
        "question": "销量最高的产品类别是哪个？该类别的总销量是多少？",
    },
    {
        "id": "q3",
        "question": "销售额最高的销售员是谁？他/她的销售额主要来自哪个产品类别？",
    },
]


def get_questions() -> list[dict[str, str]]:
    return [dict(q) for q in QUESTIONS]


# --------------------------------------------------------------------------- 标准答案
def compute_ground_truth(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """标准答案完全由数据实时计算，不依赖智能体的工具输出，也不向智能体泄露。"""
    gt: dict[str, dict[str, Any]] = {}

    region_sales = df.groupby("地区")["销售额"].sum().sort_values(ascending=False, kind="mergesort")
    top_region = str(region_sales.index[0])
    region_total = round(float(region_sales.iloc[0]), 2)
    gt["q1"] = {
        "entity_type": "地区",
        "checks": [
            {"kind": "entity", "label": "销售额最高的地区", "value": top_region},
            {"kind": "number", "label": "该地区总销售额（元）", "value": region_total, "tolerance": 0.01},
        ],
        "facts": {
            "full_ranking": [
                {"地区": str(k), "销售额": round(float(v), 2)} for k, v in region_sales.items()
            ],
        },
    }

    category_qty = df.groupby("产品类别")["数量"].sum().sort_values(ascending=False, kind="mergesort")
    top_category = str(category_qty.index[0])
    top_qty = int(round(float(category_qty.iloc[0])))
    gt["q2"] = {
        "entity_type": "产品类别",
        "checks": [
            {"kind": "entity", "label": "销量最高的产品类别", "value": top_category},
            {"kind": "number", "label": "该类别的总销量（件）", "value": top_qty, "tolerance": 0.005},
        ],
        "facts": {
            "full_ranking": [
                {"产品类别": str(k), "数量": int(round(float(v)))} for k, v in category_qty.items()
            ],
        },
    }

    person_sales = df.groupby("销售员")["销售额"].sum().sort_values(ascending=False, kind="mergesort")
    top_person = str(person_sales.index[0])
    person_total = round(float(person_sales.iloc[0]), 2)
    breakdown = (
        df[df["销售员"] == top_person]
        .groupby("产品类别")["销售额"]
        .sum()
        .sort_values(ascending=False, kind="mergesort")
    )
    top_person_category = str(breakdown.index[0])
    top_person_category_value = round(float(breakdown.iloc[0]), 2)
    gt["q3"] = {
        "entity_type": "销售员",
        "checks": [
            {"kind": "entity", "label": "销售额最高的销售员", "value": top_person},
            {"kind": "entity", "label": "该销售员销售额主要来源的产品类别", "value": top_person_category},
        ],
        "facts": {
            "salesperson_total": person_total,
            "salesperson_breakdown": [
                {"产品类别": str(k), "销售额": round(float(v), 2)} for k, v in breakdown.items()
            ],
            "breakdown_share": round(top_person_category_value / person_total * 100, 1) if person_total else 0.0,
            "full_person_ranking": [
                {"销售员": str(k), "销售额": round(float(v), 2)} for k, v in person_sales.items()
            ],
        },
    }
    return gt


# --------------------------------------------------------------------------- 判分
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?\s*(?:万|亿)?")


def extract_numbers(text: str) -> list[float]:
    """从自由文本中抽取数值，支持千分位逗号与“万/亿”单位。"""
    numbers: list[float] = []
    if not text:
        return numbers
    for match in _NUM_RE.finditer(text):
        token = match.group(0).strip()
        unit = 1.0
        if token.endswith("亿"):
            unit, token = 1e8, token[:-1]
        elif token.endswith("万"):
            unit, token = 1e4, token[:-1]
        token = token.replace(",", "").strip()
        try:
            numbers.append(float(token) * unit)
        except ValueError:
            continue
    return numbers


def check_text(text: str, checks: list[dict[str, Any]]) -> dict[str, Any]:
    """检查一段文本是否包含所有期望的实体与数值。"""
    text = text or ""
    numbers = extract_numbers(text)
    results: list[dict[str, Any]] = []
    for check in checks:
        if check["kind"] == "entity":
            expected = str(check["value"])
            found = expected in text
            results.append(
                {
                    "kind": "entity",
                    "label": check["label"],
                    "expected": expected,
                    "found": bool(found),
                }
            )
        else:
            expected = float(check["value"])
            tol = float(check.get("tolerance", 0.01))
            allowed = max(abs(expected) * tol, 1e-6)
            closest = min(numbers, key=lambda n: abs(n - expected)) if numbers else None
            found = closest is not None and abs(closest - expected) <= allowed
            results.append(
                {
                    "kind": "number",
                    "label": check["label"],
                    "expected": expected,
                    "tolerance_relative": tol,
                    "closest_extracted": closest,
                    "found": bool(found),
                }
            )
    return {
        "passed": all(r["found"] for r in results),
        "checks": results,
        "missing": [r["label"] for r in results if not r["found"]],
    }


def grade_text(question_id: str, text: str, ground_truth: dict[str, Any]) -> dict[str, Any]:
    qid = question_id.lower()
    if qid not in ground_truth:
        raise KeyError(f"未知问题编号: {question_id}")
    return check_text(text, ground_truth[qid]["checks"])


def grade_answer(question_id: str, run: dict[str, Any], ground_truth: dict[str, Any]) -> dict[str, Any]:
    """对一次完整运行判分：最终回答是否正确 + 真实工具观测中是否出现了对应证据。"""
    qid = str(run.get("question_id", question_id)).lower()
    final_answer = run.get("final_answer") or ""
    answer_check = grade_text(qid, final_answer, ground_truth)

    # 证据：只看成功的 group_sum 观测，且要求所有检查项出现在**同一条**观测里。
    # 这样 overview（列出所有取值、但没有汇总数字）或一次无关的汇总都不能冒充证据。
    evidence_chunks: list[str] = []
    for step in run.get("steps", []):
        if step.get("tool") != "group_sum":
            continue
        observation = step.get("observation") or {}
        if isinstance(observation, dict) and observation.get("ok") is True:
            evidence_chunks.append(step.get("observation_text") or "")
    checks = ground_truth[qid]["checks"]
    graded_chunks = [check_text(chunk, checks) for chunk in evidence_chunks]
    passing_chunk = next((g for g in graded_chunks if g["passed"]), None)
    if passing_chunk is not None:
        evidence_check = passing_chunk
    elif graded_chunks:
        evidence_check = max(graded_chunks, key=lambda g: sum(1 for c in g["checks"] if c["found"]))
    else:
        evidence_check = check_text("", checks)

    answered = run.get("status") == "answered" and bool(final_answer.strip())
    answer_correct = bool(answered and answer_check["passed"])
    evidence_correct = bool(evidence_check["passed"])
    return {
        "answer_correct": answer_correct,
        "evidence_correct": evidence_correct,
        "fully_correct": bool(answer_correct and evidence_correct),
        "answer_check": answer_check,
        "evidence_check": evidence_check,
        "evidence_tools": ["group_sum"] if evidence_chunks else [],
    }


def evaluate_runs(runs: list[dict[str, Any]], ground_truth: dict[str, Any]) -> dict[str, Any]:
    """汇总智能体在全部问题上的评分与运行统计。"""
    by_id = {str(r.get("question_id")): r for r in runs}
    details: list[dict[str, Any]] = []
    for q in QUESTIONS:
        qid = q["id"]
        run = by_id.get(qid, {"question_id": qid, "status": "missing", "steps": []})
        grading = grade_answer(qid, run, ground_truth)
        steps = run.get("steps", [])
        tool_steps = [s for s in steps if s.get("tool") != "final_answer"]
        details.append(
            {
                "question_id": qid,
                "question": q["question"],
                "status": run.get("status"),
                "error": run.get("error"),
                "final_answer": run.get("final_answer"),
                "evidence": run.get("evidence", ""),
                "answer_correct": grading["answer_correct"],
                "evidence_correct": grading["evidence_correct"],
                "fully_correct": grading["fully_correct"],
                "answer_check": grading["answer_check"],
                "evidence_check": grading["evidence_check"],
                "evidence_tools": grading["evidence_tools"],
                "steps": len(steps),
                "tool_steps": len(tool_steps),
                "llm_calls": run.get("llm_calls", 0),
                "parse_retries": run.get("parse_retries", 0),
                "tool_errors": run.get("tool_errors", 0),
                "llm_seconds": run.get("llm_seconds", 0.0),
                "total_seconds": run.get("total_seconds", 0.0),
            }
        )
    n = len(details)
    return {
        "details": details,
        "summary": {
            "total_questions": n,
            "answered": sum(1 for d in details if d["status"] == "answered"),
            "answer_correct": sum(1 for d in details if d["answer_correct"]),
            "evidence_correct": sum(1 for d in details if d["evidence_correct"]),
            "fully_correct": sum(1 for d in details if d["fully_correct"]),
            "total_llm_calls": sum(d["llm_calls"] for d in details),
            "total_tool_steps": sum(d["tool_steps"] for d in details),
            "total_parse_retries": sum(d["parse_retries"] for d in details),
            "total_tool_errors": sum(d["tool_errors"] for d in details),
            "total_seconds": round(sum(d["total_seconds"] for d in details), 2),
            "avg_seconds": round(sum(d["total_seconds"] for d in details) / n, 2) if n else 0.0,
        },
    }


def evaluate_baseline(baseline_runs: list[dict[str, Any]], ground_truth: dict[str, Any]) -> dict[str, Any]:
    """对无工具直答基线判分（同一评分标准）。"""
    by_id = {str(r.get("question_id")): r for r in baseline_runs}
    details: list[dict[str, Any]] = []
    for q in QUESTIONS:
        qid = q["id"]
        run = by_id.get(qid, {"question_id": qid, "answer": ""})
        check = grade_text(qid, run.get("answer") or "", ground_truth)
        details.append(
            {
                "question_id": qid,
                "question": q["question"],
                "answer": run.get("answer", ""),
                "answer_correct": bool(check["passed"]),
                "answer_check": check,
                "total_seconds": run.get("total_seconds", 0.0),
                "completion_tokens": run.get("completion_tokens", 0),
            }
        )
    return {
        "details": details,
        "summary": {
            "total_questions": len(details),
            "answer_correct": sum(1 for d in details if d["answer_correct"]),
            "total_seconds": round(sum(d["total_seconds"] for d in details), 2),
        },
    }
