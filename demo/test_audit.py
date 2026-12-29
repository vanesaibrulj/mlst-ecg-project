"""Regression tests for the frozen DS2 comparison. Run python demo/test_audit.py."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from audit import FILES, LABELS, scores, validate


class TestPredictions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.extra = [pd.read_csv(p, dtype={"record": str}) for p in FILES]

    def test_alignment(self):
        with self.assertRaisesRegex(ValueError, "rows"):
            validate(self.frame, self.extra.iloc[::-1].reset_index(drop=True))

    def test_missing_label(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            validate(self.frame.assign(xgb="?"), self.extra)

    def test_s_gate(self):
        with self.assertRaisesRegex(ValueError, "S decisions"):
            validate(self.frame.assign(svm_keep="N"), self.extra)

    def test_pooled_and_reduced(self):
        data = validate(self.frame, self.extra)
        for subset, expected in [(data, (1781, 1701, 0.7583)),
                                 (data[data.record != "232"], (400, 323, 0.6631))]:
            cm = confusion_matrix(subset.reference, subset.rf_specialist, labels=LABELS)
            self.assertEqual((cm[1].sum(), cm[1, 1]), expected[:2])
            self.assertAlmostEqual(scores(cm)[1], expected[2], places=4)

    def test_absent_class(self):
        result = scores(np.diag([10, 0, 0, 0]))
        self.assertEqual(result[1], 0.25)
        self.assertTrue(np.isnan(result[3]))


if __name__ == "__main__":
    unittest.main()
