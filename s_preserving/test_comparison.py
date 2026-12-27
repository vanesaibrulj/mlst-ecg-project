"""Check the alignment guards and every label in the generated comparison."""

import json
import unittest

import pandas as pd

from build_comparison import HERE, MODELS, check_alignment


class ComparisonTests(unittest.TestCase):
    def test_reject_misaligned_or_invalid_predictions(self):
        rows = pd.DataFrame({"record": ["100", "100"], "label": ["S", "V"]})
        saved = pd.DataFrame({"record": rows.record, "reference": rows.label, "beat": [1, 2]})
        for model in MODELS:
            saved[model] = ["S", "N"]
        check_alignment(rows, saved)
        for key, value in [("beat", 2), ("record", "200"), ("reference", "V"),
                           ("svm_keep", "F"), ("xgb_context", "?")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                broken = saved.copy()
                broken.loc[0, key] = value
                check_alignment(rows, broken)

    def test_viewer_data(self):
        path = HERE / "ECG_Comparison.html"
        if not path.is_file():
            self.skipTest("Run build_comparison.py for the offline viewer test.")
        page = path.read_text(encoding="utf-8")
        self.assertNotIn("/* VIEWER_", page)
        block = page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
        payload = json.loads(block)
        saved = pd.read_csv(HERE / "beat_predictions.csv", dtype={"record": str})
        self.assertEqual(set(payload["records"]), set(saved.record))
        self.assertEqual(payload["modelIds"], json.loads((HERE / "model_ids.json").read_text()))
        for rid, beats in saved.groupby("record"):
            record = payload["records"][rid]
            self.assertEqual(len(record["peaks"]), len(beats))
            self.assertEqual(len(record["rr"]), len(beats))
            self.assertEqual(record["truth"], "".join(beats.reference))
            self.assertEqual(set(record["pred"]), set(MODELS))
            for name in MODELS:
                self.assertEqual(record["pred"][name], "".join(beats[name]))


if __name__ == "__main__":
    unittest.main()
