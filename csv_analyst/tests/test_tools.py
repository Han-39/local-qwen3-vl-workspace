import json
import unittest

from agent.dataset import load_sales
from agent.tools import ToolRegistry, normalize_tool_name


class ToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_sales()
        cls.tools = ToolRegistry(cls.df)

    def test_overview(self):
        res = self.tools.execute("get_overview", {})
        self.assertTrue(res["ok"])
        self.assertEqual(res["rows"], 240)
        self.assertEqual(res["columns"], list(self.df.columns))
        self.assertEqual(len(res["sample_rows"]), 3)
        self.assertEqual(res["missing_counts"], {})
        self.assertEqual(res["date_range"], {"最早": self.df["日期"].min(), "最晚": self.df["日期"].max()})
        self.assertIn("华东", res["categorical_values"]["地区"])
        self.assertIn("张伟", res["categorical_values"]["销售员"])
        json.dumps(res, ensure_ascii=False)

    def test_group_sum_matches_pandas(self):
        res = self.tools.execute("group_sum", {"group_by": "地区", "metric": "销售额"})
        self.assertTrue(res["ok"])
        expected = self.df.groupby("地区")["销售额"].sum().sort_values(ascending=False)
        self.assertEqual([r["地区"] for r in res["ranking"]], list(expected.index))
        self.assertEqual(res["ranking"][0]["地区"], "华东")
        self.assertAlmostEqual(res["ranking"][0]["销售额"], round(float(expected.iloc[0]), 2), places=2)
        self.assertAlmostEqual(res["total"], round(float(expected.sum()), 2), places=2)
        self.assertEqual(len(res["ranking"]), 4)
        # 占比字符串形如 "40.2%"
        self.assertTrue(res["ranking"][0]["占比"].endswith("%"))
        self.assertEqual(len(res["ranking"]), 4)

    def test_group_sum_quantity_int(self):
        res = self.tools.execute("group_sum", {"group_by": "产品类别", "metric": "数量"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["ranking"][0]["产品类别"], "配件")
        self.assertEqual(res["ranking"][0]["数量"], int(self.df.groupby("产品类别")["数量"].sum().max()))
        self.assertIsInstance(res["ranking"][0]["数量"], int)

    def test_group_sum_filtered_breakdown(self):
        res = self.tools.execute(
            "group_sum",
            {"group_by": "产品类别", "metric": "销售额", "filter_column": "销售员", "filter_value": "张伟"},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["filter"], {"column": "销售员", "value": "张伟"})
        self.assertEqual(res["ranking"][0]["产品类别"], "手机")
        sub = self.df[self.df["销售员"] == "张伟"]
        self.assertAlmostEqual(res["total"], round(float(sub["销售额"].sum()), 2), places=2)
        self.assertEqual(len(res["ranking"]), 4)

    def test_group_sum_nested_filter_object(self):
        res = self.tools.execute(
            "group_sum",
            {"group_by": "产品类别", "metric": "销售额", "filter": {"column": "销售员", "value": "张伟"}},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["ranking"][0]["产品类别"], "手机")

    def test_alias_normalization(self):
        self.assertEqual(normalize_tool_name("Group-Sum"), "group_sum")
        self.assertEqual(normalize_tool_name("Final Answer"), "final_answer")
        res = self.tools.execute("groupsum", {"groupby": "区域", "metric": "总销售额"})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["group_by"], "地区")
        self.assertEqual(res["metric"], "销售额")
        self.assertEqual(res["ranking"][0]["地区"], "华东")

    def test_errors_are_readable_and_not_raised(self):
        cases = [
            ({"group_by": "城市", "metric": "销售额"}, "group_by"),
            ({"group_by": "地区", "metric": "利润率"}, "metric"),
            ({"metric": "销售额"}, "group_by"),
            ({"group_by": "地区"}, "metric"),
            ({"group_by": "地区", "metric": "销售额", "filter_column": "销售员"}, "同时"),
            ({"group_by": "地区", "metric": "销售额", "filter_column": "不存在列", "filter_value": "x"}, "不是数据表中的列"),
            ({"group_by": "地区", "metric": "销售额", "filter_column": "销售员", "filter_value": "不存在的人"}, "可选值"),
        ]
        for args, keyword in cases:
            res = self.tools.execute("group_sum", args)
            self.assertFalse(res["ok"], args)
            self.assertIn(keyword, res["error"], args)
        res = self.tools.execute("some_unknown_tool", {})
        self.assertFalse(res["ok"])
        self.assertIn("未知工具", res["error"])
        self.assertIn("group_sum", res["error"])
        res = self.tools.execute("group_sum", "not-json")
        self.assertFalse(res["ok"])
        res = self.tools.execute("group_sum", ["not", "dict"])
        self.assertFalse(res["ok"])

    def test_filter_preview(self):
        res = self.tools.execute("filter_preview", {"filter_column": "销售员", "filter_value": "张伟", "limit": 2})
        self.assertTrue(res["ok"])
        self.assertEqual(res["showing"], 2)
        self.assertEqual(res["matched_rows"], int((self.df["销售员"] == "张伟").sum()))
        self.assertTrue(all(r["销售员"] == "张伟" for r in res["rows"]))
        # 超过上限被钳制到 10；非法 limit 报错
        res = self.tools.execute("filter_preview", {"filter_column": "地区", "filter_value": "华东", "limit": 999})
        self.assertTrue(res["ok"])
        self.assertEqual(res["showing"], 10)
        res = self.tools.execute("filter_preview", {"filter_column": "地区", "filter_value": "华东", "limit": "abc"})
        self.assertFalse(res["ok"])
        res = self.tools.execute("filter_preview", {"filter_column": "地区", "filter_value": "火星"})
        self.assertFalse(res["ok"])
        res = self.tools.execute("filter_preview", {"filter_column": "地区"})
        self.assertFalse(res["ok"])

    def test_no_input_mutation(self):
        before = self.df.copy(deep=True)
        self.tools.execute("group_sum", {"group_by": "地区", "metric": "销售额", "filter_column": "地区", "filter_value": "华东"})
        self.tools.execute("filter_preview", {"filter_column": "产品类别", "filter_value": "手机"})
        self.assertTrue(self.df.equals(before))


if __name__ == "__main__":
    unittest.main()
