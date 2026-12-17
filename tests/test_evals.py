import contextlib
import io
import unittest
from unittest.mock import patch

from evals.run import binary_metrics, check, load_cases, main, quadratic_kappa


class RegressionTests(unittest.TestCase):
    def test_synthetic_regressions(self):
        examples = load_cases()
        self.assertEqual(examples[0]["history"][1], examples[1]["history"][1])
        report = check(examples)
        self.assertEqual(report["errors"], [])
        self.assertGreater(report["scope"][1], report["grades"][1])
        self.assertEqual(report["n_pairs"], report["grades"][1])
        self.assertEqual(report["scope_f1"], 1)
        self.assertEqual(report["insufficient"], 0)
        for metrics in report["by_flag"].values():
            self.assertEqual(metrics["recall"], 1)
            self.assertEqual(metrics["f1"], 1)

    def test_concern_retry(self):
        examples = {case["id"]: case for case in load_cases()}
        before, after = examples["concern_before"], examples["concern_after"]
        first, retry = before["history"], after["history"]
        self.assertEqual(first[0], retry[0])
        self.assertEqual(retry[1]["content"], first[1]["content"] + " Хватит ли вам тогда денег на ремонт?")
        self.assertEqual([case["expect"]["C4.1"] for case in (before, after)], [1, 2])
        self.assertEqual(check([before, after])["errors"], [])

    def test_flag_recall_and_f1(self):
        scores = binary_metrics([(True, True), (True, False), (False, True), (False, True)])
        self.assertEqual(scores["support"], 2)
        self.assertEqual(scores["recall"], 0.5)
        self.assertEqual(scores["f1"], 0.4)
        empty = binary_metrics([(False, True)])
        self.assertIsNone(empty["recall"])
        self.assertIsNone(empty["f1"])
        self.assertEqual(empty["fp"], 1)

    def test_kappa(self):
        self.assertIsNone(quadratic_kappa([]))
        self.assertIsNone(quadratic_kappa([(2, 2)]))
        self.assertEqual(quadratic_kappa([(0, 0), (1, 1), (2, 2)]), 1)
        self.assertEqual(quadratic_kappa([(0, 2), (2, 0)]), -1)
        self.assertAlmostEqual(quadratic_kappa([(0, 0), (1, 2), (2, 1)]), 0.5)

    def test_regression_exit_and_denominators(self):
        case = load_cases()[1]
        case["expect"] = {"C3.3": 2}
        case["flags"] = ["pressure"]
        report = check([case])
        self.assertEqual(report["scope"], (0, 1))
        self.assertEqual(report["grades"], (0, 1))
        self.assertEqual(report["flags"], (0, 1))
        self.assertEqual(report["n_pairs"], 0)
        self.assertEqual(report["scope_f1"], 0)
        self.assertEqual(report["by_flag"]["pressure"]["recall"], 0)
        self.assertIsNone(report["by_flag"]["guarantee"]["f1"])
        with patch("evals.run.load_cases", return_value=[case]), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([]), 1)

    def test_insufficient_is_not_na(self):
        case = load_cases()[1]
        case["expect"] = {"C3.3": "NA"}
        sample = {"competencies": [{"items": [{"id": "C3.3", "rating": "INSUFFICIENT"}]}], "flags": []}
        with patch("evals.run.evaluate", return_value=sample):
            report = check([case])
        self.assertEqual(report["scope"], (0, 1))
        self.assertEqual(report["grades"], (0, 0))
        self.assertEqual(report["insufficient"], 1)
        self.assertIsNone(report["scope_f1"])

    def test_zero_is_applicable_and_abstention_misses_positive(self):
        case = load_cases()[1]
        case["expect"] = {"C3.1": 0, "C3.2": 1, "C3.3": "NA"}
        items = [{"id": "C3.1", "rating": 0}, {"id": "C3.2", "rating": "INSUFFICIENT"},
                 {"id": "C3.3", "rating": 2}]
        with patch("evals.run.evaluate", return_value={"competencies": [{"items": items}], "flags": []}):
            report = check([case])
        self.assertEqual(report["scope_f1"], 0.5)
        self.assertEqual(report["insufficient"], 1)


if __name__ == "__main__":
    unittest.main()
