import unittest

from abcml.training import report


def entry(a_wape, b_wape):
    return {"windows": 100, "actual": {"A": {"wape": a_wape, "bias": 0.0}, "B": {"wape": b_wape, "bias": 0.0}},
            "expected": {"A": {"wape": a_wape, "bias": 0.0}, "B": {"wape": b_wape, "bias": 0.0}}}


def fake_test(b_wape, a_gain, b_gain):
    def world(gain_a, gain_b):
        return {"vs_mean_28": {"A": {"A@P90": {"fill_gain": gain_a}}, "B": {"B@P90": {"fill_gain": gain_b}}}}

    return {"nominal": {"methods": ["mean_28", "A", "B"], "overall": {"7": {"shifted": entry(0.20, b_wape)}}},
            "nominal_replenishment": {"301": world(a_gain, b_gain), "302": world(a_gain, b_gain)}}


class ReportTests(unittest.TestCase):
    def test_formatting_helpers(self):
        self.assertEqual(report.pct(0.4123), "41,2%")
        self.assertEqual(report.pct(None), "n/a")
        self.assertEqual(report.table(["a", "b"], [[1, 2]]), "| a | b |\n|---|---|\n| 1 | 2 |")

    def test_registered_decision_rule(self):
        self.assertIn("B thay A", report.decision(fake_test(0.20, 0.04, 0.06)))
        self.assertIn("A giữ vai trò", report.decision(fake_test(0.20, 0.06, 0.04)))  # B worse in replenishment
        self.assertIn("A giữ vai trò", report.decision(fake_test(0.25, 0.04, 0.06)))  # B worse on expected demand
        self.assertEqual(report.decision({"nominal": {"methods": ["mean_28", "A"]}}), "")

    def test_gain_rows(self):
        rep = {"7": {"all": {"windows": 10, "actual": {"mean_28": {"wape": 0.5}, "A": {"wape": 0.4}}}}}
        rows = report.gain_rows(rep, ("7",), ("all",), ["A"], ["mean_28"])
        self.assertEqual(rows, [["7 ngày", "all", 10, "20,0%"]])


if __name__ == "__main__":
    unittest.main()
