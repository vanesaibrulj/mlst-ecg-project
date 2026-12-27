"""Rebuild the separate, exploratory S-preserving comparison after fitting on DS1."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from train_preserving import HERE, PROJECT, CLASSES, context_features, non_s_trees, preserve
from context_evaluation import ORIGINAL, predict, test_rows
from train_context import FILES, METADATA

FAMILIES = ("svm", "rf", "xgb")


def classify(inputs):
    """Only the original model decides between class S and the other three classes."""
    # The original viewer used a different notebook run from some Git checkouts.
    # The shared predict() loader takes one directory. Assemble the two inputs there
    # temporarily so we never replace the project models.
    with TemporaryDirectory() as folder:
        stage = Path(folder)
        for name in (*ORIGINAL.values(), "xgboost_ds1_metadata.json"):
            copyfile(HERE / "first_stage" / name, stage / name)
        for name in (*FILES.values(), METADATA):
            copyfile(PROJECT / "models" / name, stage / name)
        preds, scores, fingerprints = predict(inputs, stage)
    path = HERE / "svm_nvf_ds1.joblib"
    specialist = joblib.load(path)
    fingerprints[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    preds["svm_keep"] = preserve(preds["svm"], specialist.predict(context_features(inputs)))
    for key in ("rf", "xgb"):
        preds[key + "_keep"] = preserve(preds[key], non_s_trees(scores[key + "_context"]))
    return preds, fingerprints


def evaluate(rows, preds):
    truth = rows.label.to_numpy()
    summary, cm_rows, per_class, per_record = [], [], [], []
    for key in FAMILIES:
        original = preds[key]
        np.testing.assert_array_equal(original == "S", preds[key + "_keep"] == "S")
        for version, suffix in (("Original", ""), ("Context", "_context"), ("Two-stage", "_keep")):
            if key + suffix not in preds:
                continue
            pred = preds[key + suffix]
            cm = confusion_matrix(truth, pred, labels=CLASSES)
            prec, rec, f1, n = precision_recall_fscore_support(
                truth, pred, labels=CLASSES, zero_division=0
            )
            ident = {"model": key, "version": version}
            summary.append(
                dict(
                    **ident,
                    beats=len(pred),
                    errors=(truth != pred).sum(),
                    accuracy=(truth == pred).mean(),
                    macro_f1=f1.mean(),
                    S_correct=cm[1, 1],
                    S_false_positive=cm[:, 1].sum() - cm[1, 1],
                    S_precision=prec[1],
                    S_recall=rec[1],
                    V_recall=rec[2],
                    F_recall=rec[3],
                    fixed=((original != truth) & (pred == truth)).sum(),
                    introduced=((original == truth) & (pred != truth)).sum()
                )
            )
            for j, lab in enumerate(CLASSES):
                cm_rows.append(dict(**ident, reference=lab, **dict(zip(CLASSES, cm[j]))))
                per_class.append(
                    dict(
                        **ident,
                        label=lab,
                        support=n[j],
                        correct=cm[j, j],
                        precision=prec[j],
                        recall=rec[j],
                        specificity=1 - (cm[:, j].sum() - cm[j, j]) / (len(pred) - n[j]),
                        f1=f1[j]
                    )
                )
            for rid, ix in rows.groupby("record").indices.items():
                both = (pred[ix] == "S") & (truth[ix] == "S")
                per_record.append(
                    dict(
                        **ident,
                        record=rid,
                        beats=len(ix),
                        errors=(pred[ix] != truth[ix]).sum(),
                        S_count=(truth[ix] == "S").sum(),
                        S_correct=both.sum(),
                        S_predicted=(pred[ix] == "S").sum()
                    )
                )
    for name, table in (
        ("comparison", summary),
        ("confusion", cm_rows),
        ("by_class", per_class),
        ("by_record", per_record),
    ):
        pd.DataFrame(table).to_csv(HERE / (name + ".csv"), index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))


def main():
    rows = test_rows(
        pd.read_csv(PROJECT / "data" / "processed" / "beats.csv", dtype={"record": str})
    )
    preds, ids = classify(rows.drop(columns=["label", "set"]))
    evaluate(rows, preds)
    (HERE / "model_ids.json").write_text(json.dumps(ids, indent=2) + "\n")
    exported = pd.DataFrame(
        {
            "record": rows.record,
            "beat": rows.groupby("record").cumcount() + 1,
            "reference": rows.label,
            **preds,
        }
    )
    exported.to_csv(HERE / "beat_predictions.csv", index=False)


if __name__ == "__main__":
    main()
