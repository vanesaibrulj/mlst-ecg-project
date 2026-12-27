import unittest
import pandas as pd
import numpy as np
from train_preserving import HERE, CLASSES, preserve, non_s_trees


class DecisionTests(unittest.TestCase):
    def test_original_decides_s(self):
        # Include true and false calls, but only model predictions go into preserve().
        self.assertEqual(preserve(list("SSNVF"), list("NVFFN")).tolist(), list("SSFFN"))

    def test_score_order(self):
        self.assertEqual(CLASSES, ["N", "S", "V", "F"])
        rows = [[0.3, 0.5, 0.1, 0.1], [0.1, 0.5, 0.3, 0.1], [0.1, 0.5, 0.1, 0.3]]
        self.assertEqual(non_s_trees(rows).tolist(), list("NVF"))

    def test_reject_invalid_second_stage(self):
        with self.assertRaises(ValueError):
            preserve(["N"], ["S"])
        with self.assertRaises(ValueError):
            preserve(["N"], ["N", "F"])
        with self.assertRaises(ValueError):
            non_s_trees([[0, 0, 1, float("nan")]])

    def test_exact_agreement_and_metrics_on_saved_outputs(self):
        data = pd.read_csv(HERE / "beat_predictions.csv")
        scores = pd.read_csv(HERE / "comparison.csv").set_index(["model", "version"])
        self.assertEqual((len(data), data.record.nunique()), (47527, 21))
        self.assertNotIn(202, set(data.record))
        truth = data.reference
        for family in ("svm", "rf", "xgb"):
            before = data[family]
            after = data[family + "_keep"]
            np.testing.assert_array_equal(before == "S", after == "S")
            for ver, pred in [("Original", before), ("Two-stage", after)]:
                row = scores.loc[(family, ver)]
                self.assertTrue(pred.isin(CLASSES).all())
                self.assertEqual(row.errors, int((truth != pred).sum()))
                self.assertAlmostEqual(row.accuracy, (truth == pred).mean())
                f1 = []
                for c in CLASSES:
                    correct = ((pred == c) & (truth == c)).sum()
                    f1.append(2 * correct / ((pred == c).sum() + (truth == c).sum()))
                self.assertAlmostEqual(row.macro_f1, np.mean(f1))
                self.assertAlmostEqual(row.S_recall, (pred[truth == "S"] == "S").mean())
                self.assertAlmostEqual(row.S_precision, (truth[pred == "S"] == "S").mean())


if __name__ == "__main__":
    unittest.main()
