import unittest

from agent.dataset import REQUIRED_COLUMNS, load_sales
from scripts.make_dataset import make_dataframe


class DatasetTest(unittest.TestCase):
    def test_deterministic(self):
        a = make_dataframe()
        b = make_dataframe()
        self.assertTrue(a.equals(b), "同一随机种子应生成完全一致的数据")
        self.assertEqual(len(a), 240)

    def test_schema_and_quality(self):
        df = load_sales()
        self.assertEqual(list(df.columns), REQUIRED_COLUMNS)
        self.assertEqual(len(df), 240)
        self.assertEqual(int(df.isna().sum().sum()), 0)
        self.assertEqual(df["订单号"].nunique(), 240)
        self.assertTrue((df["数量"] > 0).all())
        self.assertTrue((df["销售额"] > 0).all())
        self.assertTrue((df["利润"] > 0).all())
        self.assertTrue((df["利润"] < df["销售额"]).all())
        self.assertTrue(df["日期"].between("2025-01-01", "2025-06-30").all())

    def test_clear_answers(self):
        df = load_sales()
        region = df.groupby("地区")["销售额"].sum().sort_values(ascending=False)
        self.assertEqual(region.index[0], "华东")
        self.assertGreater(region.iloc[0], region.iloc[1] * 1.3)
        qty = df.groupby("产品类别")["数量"].sum().sort_values(ascending=False)
        self.assertEqual(qty.index[0], "配件")
        self.assertGreater(qty.iloc[0], qty.iloc[1] * 1.5)
        person = df.groupby("销售员")["销售额"].sum().sort_values(ascending=False)
        self.assertEqual(person.index[0], "张伟")
        self.assertGreater(person.iloc[0], person.iloc[1] * 1.5)
        zhang = df[df["销售员"] == "张伟"].groupby("产品类别")["销售额"].sum().sort_values(ascending=False)
        self.assertEqual(zhang.index[0], "手机")


if __name__ == "__main__":
    unittest.main()
