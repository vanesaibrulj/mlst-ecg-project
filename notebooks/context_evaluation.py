"""Run frozen ECG classifiers and compare the same patient-disjoint DS2 beats."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from xgboost import XGBClassifier

from ecg_context import context_features
from random_forest_features import CLASSES, make_features
from train_context import DS1, FILES, METADATA

DS2 = "100 103 105 111 113 117 121 123 200 210 212 213 214 219 221 222 228 231 232 233 234".split()
ORIGINAL = {"rf": "random_forest_ds1.joblib", "xgb": "xgboost_ds1.json", "svm": "svm_ds1.joblib"}
LABELS = np.array(CLASSES)


def test_rows(rows):
    """Record 202 shares a patient with training record 201."""
    train = rows.loc[rows["set"] == "train", "record"]
    test = rows.loc[(rows["set"] == "test") & (rows.record != "202")].reset_index(drop=True)
    if sorted(train.unique()) != DS1 or sorted(test.record.unique()) != DS2 or len(test) != 47527:
        raise ValueError("Expected the original DS1 and 47,527 DS2 beats excluding record 202.")
    return test


def _check_metadata(path, X):
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["classes"] != CLASSES or meta["features"] != list(X):
        raise ValueError(f"Unexpected input columns or label mapping in {path.name}")
    return meta


def predict(inputs, models):
    """Return predictions, per-class scores for average precision, and model fingerprints.

    Only load trusted joblib files. The original sklearn models use string targets in
    alphabetical order, while both context models and original XGBoost use integer IDs.
    """
    if "label" in inputs:
        raise ValueError("Pass inputs without reference labels.")
    base = make_features(inputs)
    context = context_features(inputs)
    _check_metadata(models / "xgboost_ds1_metadata.json", base)
    meta = _check_metadata(models / METADATA, context)
    if meta["training_records"] != DS1 or set(inputs.record) & set(DS1):
        raise ValueError("Unexpected training records or training/test overlap")
    predictions, scores, fingerprints = {}, {}, {}
    files = {**{k + "_context": v for k, v in FILES.items()}, **ORIGINAL}
    for name, filename in files.items():
        path = models / filename
        X = context if name.endswith("_context") else base
        if path.suffix == ".json":
            model = XGBClassifier(n_jobs=2)
            model.load_model(path)
        else:
            model = joblib.load(path)
        if list(model.feature_names_in_) != list(X):
            raise ValueError(f"Unexpected columns for {filename}")
        if name in ("rf", "svm"):
            if set(model.classes_) != set(CLASSES):
                raise ValueError(f"Unexpected classes in {filename}")
            order = [list(model.classes_).index(label) for label in CLASSES]
            predictions[name] = model.predict(X)
            # SVM supplies decision scores, not calibrated probabilities.
            values = model.decision_function(X) if name == "svm" else model.predict_proba(X)
            scores[name] = values[:, order]
        else:
            np.testing.assert_array_equal(model.classes_, np.arange(len(CLASSES)))
            scores[name] = model.predict_proba(X)
            predictions[name] = LABELS[model.predict(X).astype(int)]
            np.testing.assert_array_equal(predictions[name], LABELS[scores[name].argmax(axis=1)])
        fingerprints[filename] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return predictions, scores, fingerprints


def save_comparison(test, predictions, scores, fingerprints, report):
    """Record one fixed evaluation. No classifiers or settings are chosen here."""
    truth = test.label.to_numpy()
    summary, by_class, counts, records = [], [], [], []
    for name, pred in predictions.items():
        cm = confusion_matrix(truth, pred, labels=CLASSES)
        prec, rec, f1, support = precision_recall_fscore_support(
            truth, pred, labels=CLASSES, zero_division=0
        )
        ap = average_precision_score(truth[:, None] == LABELS, scores[name], average=None)
        summary.append(
            dict(
                model=name,
                beats=len(test),
                errors=int((truth != pred).sum()),
                accuracy=(truth == pred).mean(),
                macro_f1=f1.mean(),
                macro_average_precision=ap.mean(),
            )
        )
        for i, label in enumerate(CLASSES):
            fp = cm[:, i].sum() - cm[i, i]
            by_class.append(
                dict(
                    model=name,
                    label=label,
                    support=support[i],
                    correct=cm[i, i],
                    precision=prec[i],
                    sensitivity=rec[i],
                    specificity=1 - fp / (len(truth) - support[i]),
                    f1=f1[i],
                    average_precision=ap[i],
                )
            )
            counts.append(dict(model=name, reference=label, **dict(zip(CLASSES, cm[i]))))
        for record, idx in test.groupby("record").indices.items():
            mistakes = int((truth[idx] != pred[idx]).sum())
            records.append(
                dict(
                    model=name,
                    record=record,
                    beats=len(idx),
                    errors=mistakes,
                    accuracy=1 - mistakes / len(idx),
                )
            )
    report.mkdir(exist_ok=True)
    for suffix, rows in (
        ("test", summary),
        ("per_class", by_class),
        ("confusion", counts),
        ("by_record", records),
    ):
        pd.DataFrame(rows).to_csv(report / f"results_context_{suffix}.csv", index=False)
    (report / "context_model_ids.json").write_text(
        json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8"
    )
    print(pd.DataFrame(summary).round(4).to_string(index=False))
