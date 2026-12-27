"""冒烟检查：真实加载本地 Qwen2.5-0.5B，验证它能按协议输出一个合法的工具调用 JSON。

用法（在 csv_analyst/ 目录下）：
    ../.venv/Scripts/python.exe scripts/smoke_policy.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import SYSTEM_PROMPT, build_task_prompt  # noqa: E402
from agent.dataset import load_sales  # noqa: E402
from agent.policy import LocalQwenPolicy, parse_action  # noqa: E402
from agent.tools import ToolRegistry  # noqa: E402


def main() -> int:
    df = load_sales()
    tools = ToolRegistry(df)
    overview = tools.execute("get_overview", {})
    policy = LocalQwenPolicy()
    print("加载信息:", json.dumps(policy.info(), ensure_ascii=False))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_task_prompt("销售额最高的地区是哪个？它的总销售额是多少？", overview)},
    ]
    gen = policy.generate(messages)
    print(f"生成: {gen.seconds}s, prompt={gen.prompt_tokens} tokens, completion={gen.completion_tokens} tokens")
    print("原始输出:\n" + gen.text)
    action = parse_action(gen.text)
    print("解析动作:", action.tool, json.dumps(action.arguments, ensure_ascii=False))
    if action.tool not in ("group_sum", "get_overview", "filter_preview", "final_answer"):
        print("FAIL: 未知工具")
        return 1
    if action.tool != "final_answer":
        result = tools.execute(action.tool, action.arguments)
        print("工具结果:", json.dumps(result, ensure_ascii=False)[:400])
        if not result.get("ok"):
            print("FAIL: 工具报错")
            return 1
        messages.append({"role": "assistant", "content": gen.text})
        messages.append({"role": "user", "content": f"工具 {action.tool} 的返回结果：\n{json.dumps(result, ensure_ascii=False)}"})
        gen2 = policy.generate(messages)
        print(f"\n第二轮 {gen2.seconds}s:\n{gen2.text}")
        action2 = parse_action(gen2.text)
        print("解析动作:", action2.tool, json.dumps(action2.arguments, ensure_ascii=False))
    print("\nSMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
