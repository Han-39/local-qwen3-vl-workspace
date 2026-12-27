"""CSVAgent：ReAct 风格的单步工具调用闭环（真实 LLM + 真实 pandas 工具）。"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Iterator

from .policy import Action, ParseError, parse_action
from .tools import ALL_TOOLS, ToolRegistry

SYSTEM_PROMPT = """你是数据分析智能体“小析”，通过调用工具查询销售明细表来回答用户问题。

【数据表】
列：订单号、日期、地区、销售员、产品类别、数量、单价、销售额、利润。
group_by 只能选：地区、销售员、产品类别。metric 只能选：销售额、利润、数量。

【第一步：逐词核对问题（必须执行）】
- 问题问“销售额” → metric 必须是 "销售额"；问“销量” → metric 必须是 "数量"；问“利润” → metric 必须是 "利润"。
- 问题问“地区” → group_by "地区"；问“销售员” → "销售员"；问“产品类别” → "产品类别"。
- 绝不能把问题里的指标换成别的指标，例如问“销售额”却去查“利润”一定错误。格式示例里的分组列和指标只是举例，必须换成问题里问的。
- 如果问题同时问“哪个销售员销售额最高”和“主要来自哪个产品类别”，先按销售员汇总销售额找出第 1 名，再带上筛选筛出这个销售员按产品类别的销售额明细，最后作答。

【工具（每轮只能调用一个）】
- group_sum：按分组汇总指标并降序排名，返回 ranking 列表（第 1 名在最前）、total。
  参数：{"group_by": "<地区|销售员|产品类别>", "metric": "<销售额|利润|数量>"}
  可选筛选（两个参数必须同时给出）："filter_column": "<列名>", "filter_value": "<取值>"
- get_overview：参数 {}，查看表结构（通常不需要）。
- filter_preview：参数 {"filter_column": "<列名>", "filter_value": "<取值>"}，查看明细样例（通常不需要）。
- final_answer：参数 {"answer": "简洁完整的中文回答", "evidence": "不超过40字的关键数据摘录"}，结束任务。evidence 禁止复制整段工具结果 JSON。

【输出格式：必须严格遵守】
每轮只输出一个 JSON 对象，不要输出任何解释、括号说明或代码块。字段固定为 thought、tool、arguments：
{"thought": "简短思考", "tool": "工具名", "arguments": {参数对象}}

【决策流程：必须遵守】
1. 第一轮：根据问题选择 group_sum 和正确的 group_by、metric，调用它获取真实数据。
2. 工具返回后先做“子问题核对”：把用户问题拆成每个要回答的点，逐点检查这次 ranking 是否已经用真实数据直接回答了它。
   - 多问句例子：问题一“销售额最高的销售员是谁”，问题二“他/她的销售额主要来自哪个产品类别”。只按销售员汇总，ranking 里只有销售员和销售额，没有产品类别 → 问题二还没有被回答，绝不能调用 final_answer。
   - 这时必须再调用一次 group_sum 做细分：group_by 填问题二问的“产品类别”，metric 仍是“销售额”，并加上筛选 filter_column="销售员"、filter_value=问题一 ranking 第 1 名的人名。
3. 只有所有子问题都有真实汇总结果支撑，才允许调用 final_answer；answer 要逐点答全所有子问题，不能只答第一问。evidence 只写一句不超过 40 字的关键数据（如“名称 指标 数值 元”），绝对不要复制整段工具结果 JSON。
4. 禁止重复调用参数相同的工具。所有数字必须来自工具返回结果，禁止编造。

【输出形状（尖括号内是要你根据当前问题填写的内容，尖括号本身不要输出）】
第一轮：{"thought": "思考", "tool": "group_sum", "arguments": {"group_by": "问题问的分组列", "metric": "问题问的指标列"}}
拿到结果后的下一轮：{"thought": "思考", "tool": "final_answer", "arguments": {"answer": "简洁完整的中文回答，含第1名的名称和数值", "evidence": "不超过40字的关键数据，如：某类别 销售额 12345 元"}}"""


@dataclass
class StepRecord:
    index: int
    raw_output: str = ""
    thought: str = ""
    tool: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    observation: dict[str, Any] | None = None
    observation_text: str = ""
    parse_attempts: int = 0
    llm_seconds: float = 0.0
    completion_tokens: int = 0
    duplicate: bool = False
    final: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QuestionRun:
    question_id: str
    question: str
    status: str = "running"  # running | answered | max_steps | error
    error: str | None = None
    overview: dict[str, Any] = field(default_factory=dict)
    steps: list[StepRecord] = field(default_factory=list)
    final_answer: str | None = None
    evidence: str = ""
    llm_calls: int = 0
    parse_retries: int = 0
    tool_errors: int = 0
    llm_seconds: float = 0.0
    total_seconds: float = 0.0
    started_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["steps"] = [s.to_dict() if isinstance(s, StepRecord) else s for s in self.steps]
        return data


def build_task_prompt(question: str, overview: dict[str, Any]) -> str:
    return (
        "【本次任务】\n"
        f"用户问题：{question}\n\n"
        "程序已自动调用 get_overview，数据集概况如下（真实结果）：\n"
        f"{json.dumps(overview, ensure_ascii=False)}\n\n"
        "请从第一轮开始，只输出一个 JSON 对象。"
        "先逐词核对上面的问题：问题问的分组词填进 group_by，问题问的指标词填进 metric（“销售额”对应 metric \"销售额\"，“销量”对应 metric \"数量\"，“利润”对应 metric \"利润\"）。"
    )


class CSVAgent:
    """单步工具调用智能体。

    run_question 是生成器：每完成一次模型调用 / 工具调用就 yield 同一个 QuestionRun
    （状态持续更新），消费方在循环结束后从最后一个对象读取最终结果。
    """

    def __init__(
        self,
        policy: Any,
        tools: ToolRegistry,
        max_steps: int = 8,
        max_new_tokens: int = 320,
        max_parse_retries: int = 2,
    ):
        self.policy = policy
        self.tools = tools
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens
        self.max_parse_retries = max_parse_retries

    def run_question(self, question: str, question_id: str | None = None) -> Iterator[QuestionRun]:
        question = question.strip()
        started_wall = time.perf_counter()
        run = QuestionRun(
            question_id=question_id or f"q{int(time.time() * 1000) % 100000}",
            question=question,
            started_at=datetime.now().isoformat(timespec="seconds"),
        )
        overview = self.tools.execute("get_overview", {})
        run.overview = overview
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_task_prompt(question, overview)},
        ]
        yield run

        seen_calls: set[str] = set()
        step_index = 0
        while step_index < self.max_steps:
            step_index += 1
            step = StepRecord(index=step_index)
            run.steps.append(step)
            action: Action | None = None
            attempts = 0
            while True:
                attempts += 1
                step.parse_attempts = attempts
                result_gen = self.policy.generate(messages, max_new_tokens=self.max_new_tokens)
                run.llm_calls += 1
                run.llm_seconds = round(run.llm_seconds + float(result_gen.seconds), 3)
                step.llm_seconds = round(step.llm_seconds + float(result_gen.seconds), 3)
                step.completion_tokens += int(result_gen.completion_tokens)
                step.raw_output = result_gen.text
                try:
                    action = parse_action(result_gen.text)
                    break
                except ParseError as exc:
                    step.error = str(exc)
                    messages.append({"role": "assistant", "content": result_gen.text})
                    if len(run.steps) > 1:
                        correction = (
                            f"上一次输出无效：{exc}\n不要从头开始，也不要重复已经成功执行过的工具调用。"
                            "请先核对所有子问题是否都有真实数据支撑：若都已回答，请重新输出 final_answer"
                            "（answer 逐点答全，evidence 不超过 40 个字，只摘录关键数字，绝对不要复制整段工具结果 JSON）；"
                            "若还有子问题缺数据，请输出修正后的 group_sum 调用。只输出一个 JSON 对象。"
                        )
                    else:
                        correction = (
                            f"上一次输出无效：{exc}\n请重新只输出一个符合规定格式的 JSON 对象，不要添加其他内容。"
                            "若调用 group_sum，arguments 只能包含 group_by、metric（以及必要的 filter_column、filter_value）。"
                        )
                    messages.append(
                        {
                            "role": "user",
                            "content": correction,
                        }
                    )
                    if attempts > self.max_parse_retries:
                        run.status = "error"
                        run.error = f"第 {step_index} 步连续 {attempts} 次输出无法解析：{exc}"
                        step.tool = "invalid"
                        run.total_seconds = round(time.perf_counter() - started_wall, 2)
                        yield run
                        return
                    run.parse_retries += 1
                    yield run

            step.error = None
            step.thought = action.thought
            step.tool = action.tool
            step.arguments = action.arguments

            # ---- 终止动作 -------------------------------------------------
            if action.tool == "final_answer":
                step.final = True
                evidence = action.arguments.get("evidence", "")
                if not isinstance(evidence, str):
                    evidence = json.dumps(evidence, ensure_ascii=False)
                step.observation = {"ok": True, "tool": "final_answer", "accepted": True}
                step.observation_text = json.dumps(step.observation, ensure_ascii=False)
                run.final_answer = action.arguments["answer"].strip()
                run.evidence = evidence.strip()
                run.status = "answered"
                run.total_seconds = round(time.perf_counter() - started_wall, 2)
                yield run
                return

            # ---- 数据工具 -------------------------------------------------
            try:
                tool_result = self.tools.execute(action.tool, action.arguments)
            except Exception as exc:  # 工具异常也要变成观测，而不是让整个演示崩掉
                tool_result = {"ok": False, "tool": action.tool, "error": f"工具执行异常：{exc}"}

            canonical_call = json.dumps(
                {"tool": action.tool, "arguments": action.arguments},
                ensure_ascii=False, sort_keys=True, default=str,
            )
            if tool_result.get("ok") and action.tool in ("group_sum", "filter_preview"):
                if canonical_call in seen_calls:
                    step.duplicate = True
                    tool_result = dict(tool_result)
                    tool_result["warning"] = (
                        "你已经用完全相同的参数调用过这个工具，结果没有变化。禁止再次调用。"
                        "请核对是否所有子问题都有真实数据支撑：若是，立即调用 final_answer 逐点答全；若还有子问题缺数据，请换不同的参数调用。"
                    )
                seen_calls.add(canonical_call)

            if not tool_result.get("ok"):
                run.tool_errors += 1
            step.observation = tool_result
            obs_text = json.dumps(tool_result, ensure_ascii=False)
            step.observation_text = obs_text
            # 只把解析出的干净 JSON 写回对话历史：小模型的原始输出可能带有多余文字，
            # 原样回灌会诱导它在下一轮继续复读而不是调用终止工具。
            clean_action = json.dumps(
                {"thought": action.thought, "tool": action.tool, "arguments": action.arguments},
                ensure_ascii=False,
            )
            messages.append({"role": "assistant", "content": clean_action})
            if not tool_result.get("ok"):
                nudge = "工具返回失败。请根据 error 修正参数后再调用；若无法完成，请调用 final_answer 说明原因。"
            elif action.tool == "group_sum":
                if step.duplicate:
                    nudge = "你重复调用了相同的工具和参数。禁止再次用相同参数调用；若所有子问题都已有数据支撑，请立即调用 final_answer。"
                elif isinstance(tool_result.get("ranking"), list) and tool_result["ranking"]:
                    nudge = (
                        "请查看 ranking 并逐点核对用户问题的每个子问题是否都已被真实数据回答："
                        "如果问题问了两件事（如“谁最高”和“主要来自哪个类别”），而这次结果只回答了第一问，"
                        "下一轮必须换参数再调用 group_sum（用 filter_column/filter_value 按第 1 名筛选后按第二问的分组列汇总），不能调用 final_answer。"
                        "只有所有子问题都已有数据支撑，下一轮才调用 final_answer 逐点答全；evidence 只写不超过 40 字的关键数字，不要复制整段 JSON。"
                    )
                else:
                    nudge = "请根据结果决定下一步：若已能回答用户问题，下一轮请调用 final_answer。"
            else:
                nudge = "请根据结果决定下一步：若已能回答用户问题，下一轮请调用 final_answer；否则换一个工具或参数继续查。"
            messages.append({"role": "user", "content": f"工具 {action.tool} 的返回结果（真实数据）：\n{obs_text}\n\n{nudge}"})
            run.total_seconds = round(time.perf_counter() - started_wall, 2)
            yield run

        run.status = "max_steps"
        run.error = f"达到步数上限 {self.max_steps}，模型没有调用 final_answer。"
        run.total_seconds = round(time.perf_counter() - started_wall, 2)
        yield run

    def run(self, question: str, question_id: str | None = None) -> QuestionRun:
        """便捷方法：同步跑完并返回最终 QuestionRun。"""
        final: QuestionRun | None = None
        for final in self.run_question(question, question_id):
            pass
        assert final is not None
        return final
