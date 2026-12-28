import json
import unittest

import numpy as np
import pandas as pd

from specialist import HERE, ROOT, combine, features, metrics, rhythm_consensus


class SpecialistTests(unittest.TestCase):
    def test_reject_annotations(self):
        for field in ("label", "set"):
            with self.assertRaises(ValueError):
                features(pd.DataFrame({field: ["S"]}))

    def test_decision_boundaries(self):
        first = np.array(list("SSNNNN"))
        other = np.array(list("NVNNVF"))
        scores = np.array([0.10, 0.09, 0.89, 0.90, 1.0, 1.0])
        vote = np.array([False] * 4 + [True, True])
        actual = combine(first, other, scores, vote, 0.10, 0.90)
        np.testing.assert_array_equal(actual, list("SVNSVF"))
        with self.assertRaises(ValueError):
            combine(first, other, scores[:-1], vote, 0.10, 0.90)
        scores[0] = np.nan
        with self.assertRaises(ValueError):
            combine(first, other, scores, vote, 0.10, 0.90)

    def test_rhythm_requires_local_support(self):
        data = pd.DataFrame(
            {
                "record": np.repeat(["a", "b", "c"], 10),
                "rr_prev": ([0.6] * 6 + [1.1] * 4) * 2 + [0.7] * 10,
            }
        )
        first = np.array(list("SSSSNNNNNN" + "SSSNNNNNNN" + "SSSSNNNNNN"))
        np.testing.assert_array_equal(rhythm_consensus(data, first), [True] * 6 + [False] * 24)

    def test_grouped_selection(self):
        config = json.loads((HERE / "settings.json").read_text())
        folds = config["validation_records"]
        self.assertEqual(len(folds), 4)
        self.assertCountEqual(sum(folds.values(), []), config["training_records"])
        grid = pd.read_csv(HERE / "thresholds.csv")
        selected = grid[grid.selected]
        self.assertEqual(len(selected), 1)
        row = selected.iloc[0]
        self.assertTrue(row.all_folds_pass)
        self.assertGreaterEqual(row.S_recall, 0.70)
        self.assertEqual((row.confirm, row.promote), (config["confirm"], config["promote"]))
        validation = pd.read_csv(HERE / "validation.csv")
        self.assertEqual(set(validation.fold), set(folds) | {"pooled"})
        for _, subset in validation.groupby("fold"):
            pair = subset.set_index("model")
            for name in ["S_precision", "S_recall", "accuracy", "macro_f1"]:
                self.assertGreaterEqual(pair.loc["rf_specialist", name], pair.loc["rf_keep", name])

    def test_saved_predictions(self):
        pred = pd.read_csv(HERE / "predictions.csv", dtype={"record": str})
        original = pd.read_csv(ROOT / "s_preserving/beat_predictions.csv", dtype={"record": str})
        keys = ["record", "beat", "reference"]
        pd.testing.assert_frame_equal(pred[keys], original[keys])
        train = json.loads((HERE / "settings.json").read_text())["training_records"]
        self.assertFalse(set(pred.record) & set(train))
        protected = original.rf_keep.isin(["V", "F"])
        np.testing.assert_array_equal(pred.rf_specialist[protected], original.rf_keep[protected])
        results = pd.read_csv(HERE / "results.csv").set_index("model")
        for calls in (original.rf_keep, pred.rf_specialist):
            for field, value in metrics(pred.reference.to_numpy(), calls.to_numpy()).items():
                self.assertAlmostEqual(results.loc[calls.name, field], value)


if __name__ == "__main__":
    unittest.main()
