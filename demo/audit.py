"""Check saved beat decisions and estimate uncertainty by resampling recordings."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "s_preserving/beat_predictions.csv", ROOT / "s_specialist/predictions.csv"]
RECORDS = "100 103 105 111 113 117 121 123 200 210 212 213 214 219 221 222 228 231 232 233 234".split()
KEY = ["record", "beat", "reference"]
MODELS = "svm svm_keep rf rf_context rf_keep rf_specialist xgb xgb_context xgb_keep".split()
LABELS = list("NSVF")


def validate(frame, specialist):
    if not frame[KEY].equals(specialist[KEY]):
        raise ValueError("Prediction rows do not match by record, beat and reference")
    if len(frame) != 47527 or set(frame.record) != set(RECORDS):
        raise ValueError("Expected DS2 excluding 202")
    if not frame.beat.equals(frame.groupby("record").cumcount() + 1):
        raise ValueError("Missing or out-of-order beat")
    data = frame.assign(rf_specialist=specialist.rf_specialist)
    if not data[["reference", *MODELS]].isin(LABELS).all().all():
        raise ValueError("Missing or unknown label")
    for key in ("rf", "svm", "xgb"):
        if not data[key].eq("S").equals(data[key + "_keep"].eq("S")):
            raise ValueError(f"{key} changed its S decisions")
    return data


def read_predictions():
    return validate(*(pd.read_csv(path, dtype={"record": str}) for path in FILES))


def scores(cm):
    hits = np.diagonal(cm, axis1=-2, axis2=-1)
    actual, calls = cm.sum(-1), cm.sum(-2)
    f1 = 2 * hits / np.maximum(actual + calls, 1)
    with np.errstate(invalid="ignore"):
        return np.stack([hits.sum(-1) / actual.sum(-1), f1.mean(-1),
                         hits[..., 1] / calls[..., 1], hits[..., 1] / actual[..., 1],
                         hits[..., 2] / actual[..., 2]], axis=-1)


def compare(data):
    groups = list(data.groupby("record"))
    matrices = {}
    print("model             accuracy macroF1 S-prec S-recall V-recall")
    for key in MODELS:
        matrices[key] = np.array([confusion_matrix(g.reference, g[key], labels=LABELS)
                                  for _, g in groups])
        print(f"{key:16}", *[f"{x:7.4f}" for x in scores(matrices[key].sum(0))])
    n = len(groups)
    draws = np.random.default_rng(42).integers(n, size=(5000, n))
    def paired(key):
        return scores(matrices[key][draws].sum(1))
    delta = paired("rf_specialist") - paired("rf_keep")
    print("Specialist minus two-stage RF, paired recording bootstrap, 2.5 / 97.5 percentiles")
    for i, name in [(1, "Macro F1"), (3, "S recall")]:
        print(name, np.nanpercentile(delta[:, i], [2.5, 97.5]), np.isfinite(delta[:, i]).sum())


if __name__ == "__main__":
    data = read_predictions()
    compare(data)
    print("Without 232")
    compare(data[data.record != "232"])
