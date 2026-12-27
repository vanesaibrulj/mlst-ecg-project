"""Checks for the context features and the saved patient split."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_context import context_features
from random_forest_features import SIGNAL_COLUMNS


class ContextTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.rows = pd.DataFrame(rng.normal(size=(24, 234)), columns=SIGNAL_COLUMNS)
        self.rows["record"] = ["a", "b"] * 12
        self.rows["rr_prev"] = rng.uniform(0.4, 1.2, 24)
        self.rows["rr_next"] = rng.uniform(0.4, 1.2, 24)

    def test_no_cross_record_effect_or_label_dependence(self):
        x = context_features(self.rows)
        self.assertEqual(x.shape, (24, 46))
        self.assertEqual(list(x.index), list(self.rows.index))
        a = self.rows.loc[self.rows.record == "a"]
        pd.testing.assert_frame_equal(x.loc[a.index], context_features(a))
        self.rows["label"] = "F"
        self.rows["set"] = "test"
        pd.testing.assert_frame_equal(x, context_features(self.rows))
        self.rows.loc[self.rows.record == "b", SIGNAL_COLUMNS] = 0
        pd.testing.assert_frame_equal(x.loc[a.index], context_features(self.rows).loc[a.index])

    def test_constant_or_invalid_input(self):
        self.rows[SIGNAL_COLUMNS] = 0.0
        self.rows["rr_next"] = self.rows["rr_prev"] = 0.75
        self.assertTrue(np.isfinite(context_features(self.rows)).all().all())
        self.rows.loc[5, "rr_prev"] = 0.0
        with self.assertRaises(ValueError):
            context_features(self.rows)

    def test_saved_folds_partition_training_records(self):
        path = Path(__file__).resolve().parents[1] / "models" / "context_ds1_metadata.json"
        metadata = json.loads(path.read_text())
        records = metadata["training_records"]
        folds = metadata["validation_records"]
        self.assertEqual(len(folds), 4)
        self.assertEqual(len(set(records)), 22)
        self.assertIn("201", records)
        self.assertNotIn("202", records)
        self.assertCountEqual([r for fold in folds for r in fold], records)


if __name__ == "__main__":
    unittest.main()
