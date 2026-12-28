"""Evaluate frozen settings on the common test set. Never choose a threshold here."""

import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from specialist import (
    HERE,
    ROOT,
    XGBClassifier,
    features,
    make_features,
    non_s,
    rhythm_consensus,
    combine,
    metrics,
)
from context_evaluation import test_rows, DS1


def predict(inputs):
    settings = json.loads((HERE / "settings.json").read_text())
    if settings["training_records"] != DS1 or set(inputs.record) & set(DS1):
        raise ValueError("Unexpected training or evaluation records")
    context, x = features(inputs)
    detector = XGBClassifier(n_jobs=2)
    detector.load_model(HERE / "binary_s.json")
    if list(x) != settings["features"] or list(detector.feature_names_in_) != list(x):
        raise ValueError("Feature mismatch")
    forest = joblib.load(ROOT / "models/random_forest_ds1.joblib")
    remaining = joblib.load(ROOT / "models/context_rf_ds1.joblib")
    first = forest.predict(make_features(inputs))
    other = non_s(remaining.predict_proba(context))
    scores = detector.predict_proba(x)[:, 1]
    rhythm = rhythm_consensus(inputs, first)
    cutoffs = settings["confirm"], settings["promote"]
    return (
        dict(
            rf_keep=np.where(first == "S", "S", other),
            initial_single_threshold=combine(first, other, scores, rhythm, 0.88, 0.88),
            without_consensus=combine(first, other, scores, np.zeros(len(x), bool), *cutoffs),
            rf_specialist=combine(first, other, scores, rhythm, *cutoffs),
        ),
        rhythm,
    )


def evaluate():
    test = test_rows(pd.read_csv(ROOT / "data/processed/beats.csv", dtype={"record": str}))
    outputs, rhythm = predict(test.drop(columns=["label", "set"]))
    ref = pd.read_csv(ROOT / "s_preserving/beat_predictions.csv", dtype={"record": str})
    y = test.label.to_numpy()
    np.testing.assert_array_equal(test.record, ref.record)
    np.testing.assert_array_equal(test.groupby("record").cumcount() + 1, ref.beat)
    np.testing.assert_array_equal(y, ref.reference)
    np.testing.assert_array_equal(outputs["rf_keep"], ref.rf_keep)
    summary, per_record = [], []
    for name, pred in outputs.items():
        summary.append(dict(model=name, **metrics(y, pred)))
        for rid, ix in test.groupby("record").indices.items():
            per_record.append(
                dict(
                    model=name,
                    record=rid,
                    rhythm_candidates=int(rhythm[ix].sum()),
                    **metrics(y[ix], pred[ix])
                )
            )
    table = pd.DataFrame(summary)
    print(table.to_string(index=False))
    table.to_csv(HERE / "results.csv", index=False)
    pd.DataFrame(per_record).to_csv(HERE / "by_record.csv", index=False)
    out = ref[["record", "beat", "reference"]].copy()
    out["rf_specialist"] = outputs["rf_specialist"]
    out.to_csv(HERE / "predictions.csv", index=False)
    files = [
        HERE / "binary_s.json",
        HERE / "settings.json",
        HERE / "predictions.csv",
        ROOT / "models/random_forest_ds1.joblib",
        ROOT / "models/context_rf_ds1.joblib",
    ]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in files}
    (HERE / "model_ids.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
