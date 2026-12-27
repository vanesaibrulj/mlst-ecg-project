"""Run with python -m unittest discover -s demo from the project root."""

import base64
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import build_viewer as viewer


class ViewerTests(unittest.TestCase):
    def test_adc_encoding(self):
        # +/-127 fit in a delta. +/-128 and larger jumps require absolute int16 samples.
        samples = np.array([0, 127, 0, -128, 0, -32768, 32767], dtype=np.int32)
        self.assertEqual(
            base64.b64decode(viewer.encode_signal(samples)),
            bytes.fromhex("00 7f 81 80 80 ff 80 00 00 80 00 80 80 ff 7f"),
        )

    def test_alignment_and_rr_across_excluded_beats(self):
        adc = np.arange(1200, dtype=np.int32) + 1024
        record = SimpleNamespace(
            sig_name=["V1", "MLII"],
            fs=360,
            d_signal=np.column_stack([adc * 0, adc]),
            adc_gain=[200, 200],
            baseline=[1024, 1024],
        )
        annotations = SimpleNamespace(sample=[90, 360, 540, 720, 990], symbol=list("NNQVN"))
        beats = pd.DataFrame({"label": ["N", "V"], "rr_prev": [0.75, 0.5], "rr_next": [0.5, 0.75]})
        waves = pd.DataFrame(
            (np.array([[360], [720]]) + np.arange(-90, 144)) / 200,
            columns=viewer.SIGNAL_COLUMNS,
        )
        beats = pd.concat([beats, waves], axis=1)
        with patch.object(viewer.wfdb, "rdrecord", return_value=record), patch.object(
            viewer.wfdb, "rdann", return_value=annotations
        ):
            result = viewer.load_signal(Path("."), "demo", beats)
            self.assertEqual(result["truth"], "NV")
            self.assertEqual(result["peaks"], [360, 720])
            self.assertEqual(result["rr"], [[750, 500], [500, 750]])
            beats.loc[0, "x0"] += 0.01
            with self.assertRaisesRegex(ValueError, "timing"):
                viewer.load_signal(Path("."), "demo", beats)

    def test_standalone_file(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "example.html"
            payload = {"case": "</script>"}
            viewer.build(payload, dest)
            page = dest.read_text(encoding="utf-8")
        self.assertNotIn("/* VIEWER_", page)
        self.assertIn("function signal(", page)
        self.assertIn("function setup(", page)
        self.assertNotRegex(page, r"<(?:script|link|img)\b[^>]*(?:src|href)=")
        data = re.search(r'<script id="data" type="application/json">(.*?)</script>', page)
        self.assertEqual(json.loads(data.group(1)), payload)


if __name__ == "__main__":
    unittest.main()
