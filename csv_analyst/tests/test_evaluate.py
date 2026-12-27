import json
import unittest

from agent.dataset import load_sales
from agent.evaluate import (
    QUESTIONS,
    compute_ground_truth,
    evaluate_baseline,
    evaluate_runs,
    extract_numbers,
    grade_answer,
    grade_text,
)


def group_step(observation, tool="group_sum"):
    return {
        "index": 1,
        "tool": tool,
        "observation": observation,
        "observation_text": json.dumps(observation, ensure_ascii=False),
    }


def run_payload(qid, answer, steps, status="answered"):
    return {"question_id": qid, "question": "", "status": status, "final_answer": answer, "steps": steps}


class EvaluateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_sales()
        cls.gt = compute_ground_truth(cls.df)

    def test_ground_truth(self):
        self.assertEqual([q["id"] for q in QUESTIONS], ["q1", "q2", "q3"])
        self.assertEqual(self.gt["q1"]["checks"][0]["value"], "华东")
        self.assertEqual(self.gt["q2"]["checks"][0]["value"], "配件")
        self.assertEqual(self.gt["q3"]["checks"][0]["value"], "张伟")
        self.assertEqual(self.gt["q3"]["checks"][1]["value"], "手机")
        # 与直接分组结果一致
        self.assertAlmostEqual(self.gt["q1"]["checks"][1]["value"], float(self.df.groupby("地区")["销售额"].sum().max()), places=2)
        self.assertEqual(self.gt["q2"]["checks"][1]["value"], int(self.df.groupby("产品类别")["数量"].sum().max()))
        # 3 个问题的标准答案都由数据计算得出且非空
        json.dumps(self.gt, ensure_ascii=False)

    def test_extract_numbers(self):
        self.assertEqual(extract_numbers("总销售额为3,967,790元")[0], 3967790.0)
        self.assertAlmostEqual(extract_numbers("约396.78万元")[0], 3967800.0)
        self.assertAlmostEqual(extract_numbers("约 397 万")[0], 3970000.0)
        self.assertAlmostEqual(extract_numbers("1.2亿")[0], 1.2e8)
        self.assertEqual(extract_numbers("没有数字"), [])
        self.assertEqual(extract_numbers(""), [])
        self.assertIn(2249.0, extract_numbers("配件销量为2249件"))

    def test_number_tolerance(self):
        checks = self.gt["q1"]["checks"]
        for text in [
            "销售额最高的地区是华东，总销售额为3967790元。",
            "华东第一，销售额 3,967,790.00 元",
            "华东地区的销售额最高，约396.78万元。",
            "华东，3967790.5",
        ]:
            self.assertTrue(grade_text("q1", text, self.gt)["passed"], text)
        for text in ["华东，约300万元", "华东，总销售额为3500000元", "华北，总销售额为3967790元", "华东"]:
            self.assertFalse(grade_text("q1", text, self.gt)["passed"], text)

    def test_q2_grading(self):
        self.assertTrue(grade_text("q2", "销量最高的产品类别是配件，总销量2249件。", self.gt)["passed"])
        self.assertTrue(grade_text("q2", "配件以2,249件的销量领先。", self.gt)["passed"])
        self.assertFalse(grade_text("q2", "销量最高的是手机，共2249件。", self.gt)["passed"])
        self.assertFalse(grade_text("q2", "销量最高的是配件，共1028件。", self.gt)["passed"])
        self.assertEqual(grade_text("q2", "no idea", self.gt)["missing"], ["销量最高的产品类别", "该类别的总销量（件）"])

    def test_q3_grading(self):
        self.assertTrue(grade_text("q3", "销售额最高的销售员是张伟，他的销售额主要来自手机。", self.gt)["passed"])
        self.assertTrue(grade_text("q3", "张伟；主要来自手机类别。", self.gt)["passed"])
        self.assertFalse(grade_text("q3", "销售额最高的是张伟，主要来自笔记本电脑。", self.gt)["passed"])
        self.assertFalse(grade_text("q3", "销售额最高的是李娜，主要来自手机。", self.gt)["passed"])

    def test_evidence_requires_group_sum_observation(self):
        q1_obs = {"ok": True, "tool": "group_sum", "group_by": "地区", "metric": "销售额", "ranking": [{"rank": 1, "地区": "华东", "销售额": 3967790}], "total": 9901580}
        ok_run = run_payload("q1", "华东，总销售额3967790元。", [group_step(q1_obs)])
        result = grade_answer("q1", ok_run, self.gt)
        self.assertTrue(result["answer_correct"])
        self.assertTrue(result["evidence_correct"])
        self.assertTrue(result["fully_correct"])

        # 有正确的最终回答，但没有执行过 group_sum -> 证据不成立
        no_evidence = run_payload("q1", "华东，总销售额3967790元。", [])
        result = grade_answer("q1", no_evidence, self.gt)
        self.assertTrue(result["answer_correct"])
        self.assertFalse(result["evidence_correct"])
        self.assertFalse(result["fully_correct"])

        # overview 虽然列出了所有取值，但不能冒充汇总证据
        overview_obs = {"ok": True, "tool": "get_overview", "categorical_values": {"销售员": ["张伟", "李娜"], "产品类别": ["手机", "配件"]}}
        q3_run = run_payload("q3", "张伟，主要来自手机。", [group_step(overview_obs, tool="get_overview")])
        result = grade_answer("q3", q3_run, self.gt)
        self.assertTrue(result["answer_correct"])
        self.assertFalse(result["evidence_correct"])

        # 失败的 group_sum 也不算证据
        failed = group_step({"ok": False, "tool": "group_sum", "error": "出错，华 东 3967790"}, tool="group_sum")
        result = grade_answer("q1", run_payload("q1", "华东，总销售额3967790元。", [failed]), self.gt)
        self.assertFalse(result["evidence_correct"])

    def test_q3_evidence_needs_single_filtered_breakdown(self):
        person_obs = {
            "ok": True, "tool": "group_sum", "group_by": "销售员", "metric": "销售额",
            "ranking": [{"rank": 1, "销售员": "张伟", "销售额": 2916790}, {"rank": 2, "销售员": "李娜", "销售额": 1515210}],
            "total": 9901580,
        }
        category_obs = {
            "ok": True, "tool": "group_sum", "group_by": "产品类别", "metric": "销售额",
            "ranking": [{"rank": 1, "产品类别": "手机", "销售额": 4300000}, {"rank": 2, "产品类别": "笔记本电脑", "销售额": 3200000}],
            "total": 9901580,
        }
        # 两次独立汇总分别包含张伟和手机，但不能证明“张伟主要来自手机”
        result = grade_answer("q3", run_payload("q3", "张伟，主要来自手机。", [group_step(person_obs), group_step(category_obs)]), self.gt)
        self.assertFalse(result["evidence_correct"])
        # 带筛选的细分汇总才算证据
        filtered = {
            "ok": True, "tool": "group_sum", "group_by": "产品类别", "metric": "销售额",
            "filter": {"column": "销售员", "value": "张伟"},
            "ranking": [{"rank": 1, "产品类别": "手机", "销售额": 1800000}, {"rank": 2, "产品类别": "笔记本电脑", "销售额": 500000}],
            "total": 2916790,
        }
        result = grade_answer("q3", run_payload("q3", "张伟，主要来自手机。", [group_step(person_obs), group_step(filtered)]), self.gt)
        self.assertTrue(result["answer_correct"])
        self.assertTrue(result["evidence_correct"])

    def test_evaluate_runs_summary(self):
        q1_obs = {"ok": True, "tool": "group_sum", "group_by": "地区", "metric": "销售额", "ranking": [{"rank": 1, "地区": "华东", "销售额": 3967790}], "total": 9901580}
        runs = [
            {**run_payload("q1", "华东，总销售额3967790元。", [group_step(q1_obs), {"index": 2, "tool": "final_answer", "observation": {"ok": True}}]), "llm_calls": 2, "total_seconds": 1.0, "tool_errors": 0, "parse_retries": 0},
            {**run_payload("q2", "配件，2249件", [], status="max_steps"), "llm_calls": 8, "total_seconds": 3.0, "tool_errors": 2, "parse_retries": 1},
        ]
        evaluation = evaluate_runs(runs, self.gt)
        summary = evaluation["summary"]
        self.assertEqual(summary["total_questions"], 3)
        # q2 状态不是 answered -> 即使文字对了也不算答对
        q2 = evaluation["details"][1]
        self.assertFalse(q2["answer_correct"])
        self.assertEqual(summary["answer_correct"], 1)
        self.assertEqual(summary["evidence_correct"], 1)
        self.assertEqual(summary["fully_correct"], 1)
        self.assertEqual(summary["answered"], 1)
        self.assertEqual(summary["total_llm_calls"], 10)
        self.assertEqual(summary["total_tool_errors"], 2)
        self.assertEqual(summary["total_parse_retries"], 1)
        self.assertAlmostEqual(summary["total_seconds"], 4.0)
        self.assertEqual(evaluation["details"][2]["status"], "missing")
        json.dumps(evaluation, ensure_ascii=False)

    def test_evaluate_baseline(self):
        runs = [
            {"question_id": "q1", "answer": "华东，约396.78万元", "total_seconds": 0.5},
            {"question_id": "q2", "answer": "手机，销量最高。", "total_seconds": 0.4},
            {"question_id": "q3", "answer": "张伟，主要来自笔记本电脑。", "total_seconds": 0.6},
        ]
        evaluation = evaluate_baseline(runs, self.gt)
        self.assertEqual(evaluation["summary"]["answer_correct"], 1)
        self.assertEqual(evaluation["summary"]["total_questions"], 3)
        self.assertEqual(evaluation["details"][0]["answer_correct"], True)
        self.assertEqual(evaluation["details"][1]["answer_correct"], False)
        json.dumps(evaluation, ensure_ascii=False)

    def test_ground_truth_does_not_mutate(self):
        before = self.df.copy(deep=True)
        compute_ground_truth(self.df)
        self.assertTrue(self.df.equals(before))


if __name__ == "__main__":
    unittest.main()
