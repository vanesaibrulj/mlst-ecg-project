"""Build a self-contained ECG comparison from the saved predictions and local signals."""

import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEMO = ROOT / "demo"
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(ROOT / "notebooks"))
from build_viewer import CLASSES, FS, load_signal, add_specialist
from context_evaluation import test_rows

MODELS = ("svm", "svm_keep", "rf", "rf_context", "rf_keep", "xgb", "xgb_context", "xgb_keep")


def check_alignment(test, saved):
    """Catch misaligned or malformed rows before binding predictions to the waveform."""
    if not (test.record.equals(saved.record) and test.label.equals(saved.reference)
            and (test.groupby("record").cumcount() + 1).equals(saved.beat)):
        raise ValueError("The saved predictions do not line up with the test set.")
    if not saved[list(MODELS)].isin(CLASSES).all().all():
        raise ValueError("Missing or unexpected class in the predictions.")
    for family in ("svm", "rf", "xgb"):
        if not saved[family].eq("S").equals(saved[family + "_keep"].eq("S")):
            raise ValueError(f"An S decision changed for {family}.")


def prepare():
    path = ROOT / "data"
    rows = pd.read_csv(path / "processed" / "beats.csv", dtype={"record": str})
    test = test_rows(rows)
    saved = pd.read_csv(HERE / "beat_predictions.csv", dtype={"record": str})
    check_alignment(test, saved)
    records = {}
    for rid, part in test.groupby("record", sort=True):
        record = load_signal(path / "raw", rid, part)
        record["pred"] = {name: "".join(saved.loc[part.index, name]) for name in MODELS}
        records[rid] = record
    ids = json.loads((HERE / "model_ids.json").read_text(encoding="utf-8"))
    add_specialist(records, ids)
    return dict(fs=FS, classes=CLASSES, modelIds=ids, records=records)


def render(payload):
    html = (HERE / "comparison.template.html").read_text(encoding="utf-8")
    styles = (DEMO / "viewer.css", HERE / "comparison.css")
    scripts = (DEMO / "signal.js", HERE / "comparison.js")
    html = html.replace("/* VIEWER_STYLES */", "\n".join(p.read_text(encoding="utf-8") for p in styles))
    html = html.replace("/* VIEWER_APP */", "\n".join(p.read_text(encoding="utf-8") for p in scripts))
    data = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    return html.replace("/* VIEWER_DATA */", data)


if __name__ == "__main__":
    output = HERE / "ECG_Comparison.html"
    payload = prepare()
    output.write_text(render(payload), encoding="utf-8")
    print(f"Saved {output} ({output.stat().st_size / 1e6:.1f} MB) with {len(payload['records'])} records.")
