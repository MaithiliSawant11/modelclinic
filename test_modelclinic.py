"""Regression tests for the two demo notebooks and the split-aware baseline."""

from pathlib import Path
import unittest

from modelclinic import audit_csv, audit_notebook


EXAMPLES = Path(__file__).parent / "examples"


class ModelClinicTests(unittest.TestCase):
    def test_flags_only_pre_split_example_and_cites_cells(self):
        risky = audit_notebook(EXAMPLES / "fit_before_split.ipynb")["findings"]
        corrected = audit_notebook(EXAMPLES / "fit_after_split.ipynb")["findings"]
        self.assertEqual(len(risky), 1)
        self.assertEqual(risky[0]["fit"], {"cell": 3, "line": 1})
        self.assertEqual(risky[0]["split"], {"cell": 4, "line": 1})
        self.assertEqual(corrected, [])

    def test_accuracy_can_hide_zero_minority_recall(self):
        results = audit_csv(EXAMPLES / "synthetic_events.csv", "success", "partition", "prediction")
        baseline = results["majority_baseline"]
        predictions = results["supplied_predictions"]
        self.assertEqual(results["test_rows_with_train_feature_match"], 1)
        self.assertEqual(baseline["prediction"], "1")
        self.assertEqual(baseline["accuracy"], 0.9)
        self.assertEqual(predictions["accuracy"], baseline["accuracy"])
        self.assertEqual(predictions["balanced_accuracy"], 0.5)
        self.assertEqual(predictions["recall_by_class"]["0"], 0)

    def test_csv_without_predictions_still_reports_baseline(self):
        results = audit_csv(EXAMPLES / "synthetic_events.csv", "success", "partition")
        self.assertNotIn("supplied_predictions", results)
        self.assertEqual(results["majority_baseline"]["accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
