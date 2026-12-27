import json
import unittest

from agent.agent import CSVAgent
from agent.dataset import load_sales
from agent.policy import GenerationResult
from agent.tools import ToolRegistry


class FakePolicy:
    """按脚本逐条返回预设输出，模拟真实策略的接口。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.seen_messages = []
        self.max_new_tokens_seen = []

    def generate(self, messages, max_new_tokens=320):
        self.seen_messages.append([dict(m) for m in messages])
        self.max_new_tokens_seen.append(max_new_tokens)
        text = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return GenerationResult(text=text, prompt_tokens=100, completion_tokens=20, seconds=0.01)


GROUP_CALL = '{"thought": "按地区汇总销售额", "tool": "group_sum", "arguments": {"group_by": "地区", "metric": "销售额"}}'
FINAL_CALL = '{"thought": "已有排名第一的结果", "tool": "final_answer", "arguments": {"answer": "销售额最高的地区是华东，总销售额为3967790元。", "evidence": "group_sum 排名第一：华东 3967790"}}'
BAD_METRIC_CALL = '{"thought": "试试利润率", "tool": "group_sum", "arguments": {"group_by": "地区", "metric": "利润率"}}'


class AgentLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_sales()

    def make_agent(self, responses, **kwargs):
        self.policy = FakePolicy(responses)
        self.tools = ToolRegistry(self.df)
        return CSVAgent(self.policy, self.tools, **kwargs)

    def test_happy_path(self):
        agent = self.make_agent([GROUP_CALL, FINAL_CALL])
        run = agent.run("销售额最高的地区是哪个？它的总销售额是多少？", "q1")
        self.assertEqual(run.status, "answered")
        self.assertEqual(len(run.steps), 2)
        self.assertEqual(run.llm_calls, 2)
        self.assertEqual(run.parse_retries, 0)
        self.assertEqual(run.tool_errors, 0)
        first = run.steps[0]
        self.assertEqual(first.tool, "group_sum")
        self.assertTrue(first.observation["ok"])
        self.assertEqual(first.observation["ranking"][0]["地区"], "华东")
        self.assertAlmostEqual(first.observation["ranking"][0]["销售额"], 3967790.0, places=2)
        self.assertIn('"ok": true', first.observation_text)
        self.assertTrue(run.steps[1].final)
        self.assertIn("华东", run.final_answer)
        self.assertIn("3967790", run.final_answer)
        self.assertIn("3967790", run.evidence)
        # 初始消息里带有真实 overview，且工具观测被回填给第二轮模型调用
        first_prompt = "\n".join(m["content"] for m in self.policy.seen_messages[1])
        self.assertIn("group_sum", first_prompt)
        self.assertIn("工具 group_sum 的返回结果", first_prompt)
        self.assertIn("华东", first_prompt)
        # 返回值可 JSON 序列化
        json.dumps(run.to_dict(), ensure_ascii=False)
        self.assertEqual(run.to_dict()["steps"][0]["tool"], "group_sum")

    def test_parse_retry_then_success(self):
        fenced = "```json\n" + GROUP_CALL + "\n```"
        agent = self.make_agent(["今天先看看数据吧", fenced, FINAL_CALL])
        run = agent.run("q", "q1")
        self.assertEqual(run.status, "answered")
        self.assertEqual(run.llm_calls, 3)
        self.assertEqual(run.parse_retries, 1)
        self.assertEqual(run.steps[0].parse_attempts, 2)
        self.assertEqual(len(run.steps), 2)
        retry_prompt = "\n".join(m["content"] for m in self.policy.seen_messages[1])
        self.assertIn("上一次输出无效", retry_prompt)

    def test_persistent_invalid_output_stops(self):
        agent = self.make_agent(["我不知道", "还是不知道", "真的不知道"], max_parse_retries=2)
        run = agent.run("q", "q1")
        self.assertEqual(run.status, "error")
        self.assertEqual(run.llm_calls, 3)  # 首次 + 2 次重试
        self.assertEqual(run.parse_retries, 2)
        self.assertEqual(len(run.steps), 1)
        self.assertEqual(run.steps[0].parse_attempts, 3)
        self.assertIsNone(run.final_answer)
        self.assertIn("无法解析", run.error)

    def test_tool_error_fed_back_and_recovered(self):
        agent = self.make_agent([BAD_METRIC_CALL, GROUP_CALL, FINAL_CALL])
        run = agent.run("q", "q1")
        self.assertEqual(run.status, "answered")
        self.assertEqual(run.tool_errors, 1)
        self.assertEqual(len(run.steps), 3)
        self.assertFalse(run.steps[0].observation["ok"])
        self.assertIn("metric", run.steps[0].observation["error"])
        second_round = "\n".join(m["content"] for m in self.policy.seen_messages[1])
        self.assertIn("metric 必须是", second_round)
        self.assertIn("利润率", second_round)

    def test_unknown_tool_is_observation(self):
        unknown = '{"thought": "清空数据", "tool": "drop_table", "arguments": {}}'
        agent = self.make_agent([unknown, GROUP_CALL, FINAL_CALL])
        run = agent.run("q", "q1")
        self.assertEqual(run.status, "answered")
        self.assertEqual(run.tool_errors, 1)
        self.assertFalse(run.steps[0].observation["ok"])
        self.assertIn("未知工具", run.steps[0].observation["error"])
        self.assertIn("可用工具", run.steps[0].observation["error"])

    def test_max_steps(self):
        agent = self.make_agent([GROUP_CALL], max_steps=2)
        run = agent.run("q", "q1")
        self.assertEqual(run.status, "max_steps")
        self.assertEqual(len(run.steps), 2)
        self.assertEqual(run.llm_calls, 2)
        self.assertIn("上限", run.error)
        self.assertIsNone(run.final_answer)

    def test_duplicate_call_warns(self):
        agent = self.make_agent([GROUP_CALL, GROUP_CALL, FINAL_CALL], max_steps=3)
        run = agent.run("q", "q1")
        self.assertEqual(run.status, "answered")
        self.assertFalse(run.steps[0].duplicate)
        self.assertTrue(run.steps[1].duplicate)
        self.assertIn("warning", run.steps[1].observation)
        self.assertIn("final_answer", run.steps[1].observation["warning"])
        prompt_after = "\n".join(m["content"] for m in self.policy.seen_messages[2])
        self.assertIn("warning", prompt_after)

    def test_final_answer_missing_then_retry(self):
        empty_final = '{"thought": "答", "tool": "final_answer", "arguments": {"evidence": "有证据但没回答"}}'
        agent = self.make_agent([GROUP_CALL, empty_final, FINAL_CALL])
        run = agent.run("q", "q1")
        self.assertEqual(run.status, "answered")
        self.assertEqual(run.parse_retries, 1)
        self.assertEqual(len(run.steps), 2)
        self.assertEqual(run.steps[1].parse_attempts, 2)

    def test_generator_yields_progressively(self):
        agent = self.make_agent([GROUP_CALL, FINAL_CALL])
        statuses = []
        seen_steps = []
        for run in agent.run_question("q", "q1"):
            statuses.append(run.status)
            seen_steps.append(len(run.steps))
        self.assertEqual(statuses[0], "running")
        self.assertEqual(statuses[-1], "answered")
        self.assertEqual(seen_steps, [0, 1, 2])
        self.assertLessEqual(max(seen_steps), 2)
        # 生成器内同一个对象被持续更新
        self.assertEqual(run.status, "answered")
        self.assertIsNotNone(run.final_answer)
        self.assertGreaterEqual(run.total_seconds, 0)


if __name__ == "__main__":
    unittest.main()
