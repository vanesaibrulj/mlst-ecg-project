"""Build a portable, offline educational ECG viewer from the MLST project outputs."""

import argparse
import base64
import json
import hashlib
from pathlib import Path
import sys
import webbrowser

import numpy as np
import pandas as pd
import wfdb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "notebooks"))
from random_forest_features import CLASSES, SIGNAL_COLUMNS

LABELS = {
    s: group
    for group, symbols in {"N": "NLRej", "S": "AaJS", "V": "VE", "F": "F", "Q": "/fQ"}.items()
    for s in symbols
}
FS = 360


def encode_signal(adc):
    """Store small successive ADC changes in one byte. 128 introduces an absolute int16."""
    if not -32768 <= adc.min() <= adc.max() <= 32767:
        raise ValueError("The viewer expects 16-bit samples.")
    delta = np.diff(adc.astype(np.int32), prepend=0)
    absolute = np.abs(delta) > 127
    offsets = np.arange(len(adc)) + 2 * np.cumsum(absolute) - 2 * absolute
    raw = np.empty(len(adc) + 2 * absolute.sum(), dtype=np.uint8)
    raw[offsets] = np.where(absolute, 128, delta & 255)
    markers = offsets[absolute]
    raw[markers + 1] = adc[absolute] & 255
    raw[markers + 2] = (adc[absolute] >> 8) & 255
    return base64.b64encode(raw).decode("ascii")


def read_record(folder, rid, labels):
    path = str(folder / rid)
    rec = wfdb.rdrecord(path, physical=False)
    ann = wfdb.rdann(path, "atr")
    channel = rec.sig_name.index("MLII")
    if rec.fs != FS:
        raise ValueError(f"Unexpected sampling frequency in {rid}")
    adc = rec.d_signal[:, channel].astype(np.int32)
    gain = float(rec.adc_gain[channel])
    base = int(rec.baseline[channel])
    events = [(int(i), LABELS[s]) for i, s in zip(ann.sample, ann.symbol) if s in LABELS]
    # Keep Q events until both RR intervals have been calculated, as in notebook 01.
    peaks = np.array([i for i, label in events])
    keep = [
        i
        for i in range(1, len(events) - 1)
        if events[i][1] != "Q" and 90 <= peaks[i] <= len(adc) - 144
    ]
    k = np.array(keep)
    pos = peaks[k]
    truth = "".join(events[i][1] for i in keep)
    if len(labels) != len(pos) or "".join(labels) != truth:
        raise ValueError(f"Labels or beat count disagree with notebook 01 for record {rid}.")
    rr = np.column_stack((pos - peaks[k - 1], peaks[k + 1] - pos)) / FS
    return dict(
        samples=len(adc),
        gain=gain,
        baseline=base,
        signal=encode_signal(adc),
        peaks=pos.tolist(),
        truth=truth,
        rr=np.rint(rr * 1000).astype(int).tolist(),
    ), adc, pos, rr


def load_signal(folder, rid, beats):
    data, adc, pos, rr = read_record(folder, rid, beats.label)
    base, gain = data["baseline"], data["gain"]
    waves = (adc[pos[:, None] + np.arange(-90, 144)] - base) / gain
    if not (
        np.allclose(waves, beats[SIGNAL_COLUMNS], atol=0.00051, rtol=0)
        and np.allclose(rr, beats[["rr_prev", "rr_next"]], atol=0.00051, rtol=0)
    ):
        raise ValueError(f"Signal timing differs from the processed data for {rid}.")
    return data


def add_specialist(records, ids):
    """Bind saved predictions to matching records, annotations and forest versions."""
    directory = ROOT / "s_specialist"
    fingerprint = json.loads((directory / "model_ids.json").read_text())
    for name, expected in fingerprint.items():
        if name in ids:
            actual = ids[name]
        else:
            actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()[:12]
        if actual != expected:
            raise ValueError(f"Specialist mismatch for {name}. Rerun s_specialist/evaluate_s.py.")
    saved = pd.read_csv(directory / "predictions.csv", dtype={"record": str})
    if set(saved.record) != set(records) or not saved.rf_specialist.isin(CLASSES).all():
        raise ValueError("Invalid specialist recordings or labels")
    for rid, group in saved.groupby("record"):
        if ("".join(group.reference) != records[rid]["truth"]
                or not np.array_equal(group.beat, np.arange(1, len(group) + 1))):
            raise ValueError(f"Misaligned specialist beat in record {rid}")
        records[rid]["pred"]["rf_specialist"] = "".join(group.rf_specialist)
    ids.update(fingerprint)


def prepare(data, models, report=None):
    from context_evaluation import predict, save_comparison, test_rows

    csv = data / "processed" / "beats.csv"
    if not csv.is_file() or not (data / "raw" / "100.atr").is_file():
        raise FileNotFoundError(
            "Run notebooks/01_data_processing.ipynb first to prepare raw and processed data."
        )
    rows = pd.read_csv(csv, dtype={"record": str})
    test = test_rows(rows)
    predictions, scores, ids = predict(test.drop(columns=["label", "set"]), models)
    records = {}
    for rid, part in test.groupby("record", sort=True):
        r = load_signal(data / "raw", rid, part)
        r["pred"] = {name: "".join(y[part.index]) for name, y in predictions.items()}
        records[rid] = r
        print(f"Record {rid} · {len(part):,} verified beats")
    viewer_ids = ids.copy()
    add_specialist(records, viewer_ids)
    if report is not None:
        save_comparison(test, predictions, scores, ids, report)
    return dict(fs=FS, classes=CLASSES, records=records, modelIds=viewer_ids)


def build(payload, output):
    html = (HERE / "viewer.template.html").read_text(encoding="utf-8")
    html = html.replace("/* VIEWER_STYLES */", (HERE / "viewer.css").read_text(encoding="utf-8"))
    script = "\n".join(
        (HERE / file).read_text(encoding="utf-8") for file in ("signal.js", "viewer.js")
    )
    html = html.replace("/* VIEWER_APP */", script)
    html = html.replace(
        "/* VIEWER_DATA */", json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    )
    output.write_text(html, encoding="utf-8")
    print(f"Saved {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--open", action="store_true", help="Open the finished viewer in your browser"
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=ROOT / "models",
        help="Directory containing the five trusted model files and their metadata",
    )
    parser.add_argument("--report", action="store_true", help="Also write test metrics to report/")
    args = parser.parse_args()
    dest = HERE / "ECG_Viewer.html"
    build(prepare(ROOT / "data", args.models_dir, ROOT / "report" if args.report else None), dest)
    if args.open:
        webbrowser.open(dest.as_uri())