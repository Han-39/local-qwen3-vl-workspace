import unittest

from agent.policy import ParseError, normalize_tool_name, parse_action


class ParserTest(unittest.TestCase):
    def test_plain_json(self):
        action = parse_action('{"thought": "按地区汇总销售额", "tool": "group_sum", "arguments": {"group_by": "地区", "metric": "销售额"}}')
        self.assertEqual(action.tool, "group_sum")
        self.assertEqual(action.arguments["group_by"], "地区")
        self.assertEqual(action.thought, "按地区汇总销售额")

    def test_fenced_and_prose(self):
        text = '好的，我来查询：\n```json\n{"thought": "看排名", "tool": "group_sum", "arguments": {"group_by": "地区", "metric": "利润"}}\n```\n希望有帮助。'
        action = parse_action(text)
        self.assertEqual(action.tool, "group_sum")
        self.assertEqual(action.arguments["metric"], "利润")

    def test_nested_braces_and_escaped_quotes(self):
        text = '前缀 {"thought": "答案里有 {花括号} 和 \\"引号\\"", "tool": "final_answer", "arguments": {"answer": "含 } 的答案", "evidence": "{\\"x\\": 1}"}} 后缀 {"other": 1}'
        action = parse_action(text)
        self.assertEqual(action.tool, "final_answer")
        self.assertEqual(action.arguments["answer"], "含 } 的答案")
        self.assertIn("花括号", action.thought)

    def test_unknown_tool_name_preserved(self):
        action = parse_action('{"thought": "", "tool": "drop_table", "arguments": {}}')
        self.assertEqual(action.tool, "drop_table")
        self.assertEqual(normalize_tool_name("Group-Sum"), "group_sum")
        self.assertEqual(normalize_tool_name("finalanswer"), "final_answer")

    def test_alias_keys_and_string_arguments(self):
        a = parse_action('{"tool": "Group-Sum", "args": "{\\"group_by\\": \\"地区\\", \\"metric\\": \\"销售额\\"}"}')
        self.assertEqual(a.tool, "group_sum")
        self.assertEqual(a.arguments["group_by"], "地区")
        a = parse_action('{"thought": "done", "tool": "final_answer", "answer": "华东最高。", "evidence": "工具结果"}')
        self.assertEqual(a.arguments["answer"], "华东最高。")
        self.assertEqual(a.arguments["evidence"], "工具结果")
        a = parse_action('{"tool": "get_overview"}')
        self.assertEqual(a.tool, "get_overview")
        self.assertEqual(a.arguments, {})

    def test_invalid_outputs(self):
        bad = [
            "",
            "   ",
            "我想先看看数据。",
            "{not valid json}",
            '{"thought": "x", "arguments": {}}',
            '{"tool": "", "arguments": {}}',
            '{"tool": "group_sum", "arguments": ["地区", "销售额"]}',
            '{"tool": "group_sum", "arguments": "地区"}',
            '{"tool": "final_answer", "arguments": {"evidence": "缺回答"}}',
            '{"tool": "final_answer", "arguments": {"answer": "   "}}',
        ]
        for text in bad:
            with self.assertRaises(ParseError, msg=text):
                parse_action(text)

    def test_parse_error_is_value_error(self):
        with self.assertRaises(ValueError):
            parse_action("nothing here")


if __name__ == "__main__":
    unittest.main()
