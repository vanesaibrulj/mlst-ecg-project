"""Check the alignment guards and every label in the generated comparison."""

import hashlib
import json
import unittest

import pandas as pd

from build_comparison import HERE, MODELS, check_alignment
from context_evaluation import ORIGINAL
from train_context import FILES


def read_viewer(path):
    page = path.read_text(encoding="utf-8")
    if "/* VIEWER_" in page:
        raise ValueError(f"Unfilled template in {path.name}")
    block = page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    return json.loads(block)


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

    def test_published_model_versions(self):
        """Both viewers and the two result tables must describe the same five models."""
        root = HERE.parent
        explorer = json.loads((root / "report" / "context_model_ids.json").read_text())
        comparison = json.loads((HERE / "model_ids.json").read_text())
        shared = set(ORIGINAL.values()) | set(FILES.values())
        self.assertEqual(set(explorer), shared)
        for name in shared:
            with self.subTest(model=name):
                data = (root / "models" / name).read_bytes()
                actual = hashlib.sha256(data).hexdigest()[:12]
                self.assertEqual(actual, explorer[name])
                self.assertEqual(actual, comparison[name])
                if name in ORIGINAL.values():
                    self.assertEqual(data, (HERE / "first_stage" / name).read_bytes())

    def test_explorer_predictions(self):
        path = HERE.parent / "demo" / "ECG_Viewer.html"
        if not path.is_file():
            self.skipTest("Build the default Explorer to check its predictions.")
        payload = read_viewer(path)
        saved = pd.read_csv(HERE / "beat_predictions.csv", dtype={"record": str})
        self.assertEqual(set(payload["records"]), set(saved.record))
        for rid, beats in saved.groupby("record"):
            record = payload["records"][rid]
            self.assertEqual(record["truth"], "".join(beats.reference))
            for name in (key for key in MODELS if not key.endswith("_keep")):
                with self.subTest(record=rid, model=name):
                    self.assertTrue(record["pred"][name] == "".join(beats[name]),
                                    "Explorer and the saved comparison disagree.")

    def test_specialist_in_both_viewers(self):
        saved = pd.read_csv(HERE.parent / "s_specialist/predictions.csv", dtype={"record": str})
        for path in [HERE / "ECG_Comparison.html", HERE.parent / "demo/ECG_Viewer.html"]:
            if not path.exists():
                self.skipTest("Build both viewers first.")
            payload = read_viewer(path)
            for rid, beats in saved.groupby("record"):
                record = payload["records"][rid]
                self.assertEqual("".join(beats.reference), record["truth"])
                self.assertEqual("".join(beats.rf_specialist), record["pred"]["rf_specialist"])

    def test_viewer_data(self):
        path = HERE / "ECG_Comparison.html"
        if not path.is_file():
            self.skipTest("Run build_comparison.py for the offline viewer test.")
        payload = read_viewer(path)
        saved = pd.read_csv(HERE / "beat_predictions.csv", dtype={"record": str})
        self.assertEqual(set(payload["records"]), set(saved.record))
        hashes = json.loads((HERE / "model_ids.json").read_text())
        hashes.update(json.loads((HERE.parent / "s_specialist/model_ids.json").read_text()))
        self.assertEqual(payload["modelIds"], hashes)
        for rid, beats in saved.groupby("record"):
            record = payload["records"][rid]
            self.assertEqual(len(record["peaks"]), len(beats))
            self.assertEqual(len(record["rr"]), len(beats))
            self.assertEqual(record["truth"], "".join(beats.reference))
            self.assertEqual(set(record["pred"]), set(MODELS) | {"rf_specialist"})
            for name in MODELS:
                self.assertEqual(record["pred"][name], "".join(beats[name]))


if __name__ == "__main__":
    unittest.main()
