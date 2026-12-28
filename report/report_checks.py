"""Additional report analyses. Run after notebook 01 using the pinned environment."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "notebooks"))
from context_evaluation import test_rows
from random_forest_features import CLASSES, make_features, RR_COLUMNS, SIGNAL_COLUMNS


def scores(y, p):
    recall = recall_score(y, p, labels=CLASSES, average=None, zero_division=0)
    return dict(accuracy=accuracy_score(y, p),
                macro_f1=f1_score(y, p, labels=CLASSES, average="macro", zero_division=0),
                **{f"recall_{c}": r for c, r in zip(CLASSES, recall)})


def matched_baselines(train, test):
    # Same feature order, scaling and hyperparameters as notebook 02.
    cols = RR_COLUMNS + SIGNAL_COLUMNS
    rows = [{"model": "Majority N", **scores(test.label, np.full(len(test), "N"))}]
    for weight in (None, "balanced"):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=weight))
        lr.fit(train[cols].values, train.label.values)
        rows.append({"model": "Logistic " + (weight or "plain"),
                     **scores(test.label, lr.predict(test[cols].values))})
    return pd.DataFrame(rows)


def permutation_check(test):
    # Shuffle an entire feature group together, only among beats of the same record.
    x = make_features(test.drop(columns=["label", "set"]))
    rf = joblib.load(ROOT / "models/random_forest_ds1.joblib")
    pred = rf.predict(x)
    saved = pd.read_csv(ROOT / "s_preserving/beat_predictions.csv", dtype={"record": str})
    np.testing.assert_array_equal(saved.record, test.record)
    np.testing.assert_array_equal(saved.reference, test.label)
    np.testing.assert_array_equal(saved.rf, pred)
    base = scores(test.label, pred)
    rows = []
    groups = test.groupby("record").indices
    rng = np.random.default_rng(42)
    for repeat in range(1, 11):
        order = np.arange(len(test))
        for ix in groups.values():
            order[ix] = rng.permutation(ix)
        for name, cols in (("RR timing", x.columns[:4]), ("Waveform", x.columns[4:])):
            altered = x.copy()
            altered[cols] = x[cols].to_numpy()[order]
            metrics = scores(test.label, rf.predict(altered))
            rows.append(dict(group=name, repeat=repeat, **metrics,
                             drop_macro_f1=base["macro_f1"] - metrics["macro_f1"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data/processed/beats.csv", dtype={"record": str})
    test = test_rows(df)
    baselines = matched_baselines(df.loc[df["set"] == "train"], test)
    baselines.to_csv(HERE / "matched_baselines.csv", index=False)
    print(baselines.to_string(index=False))
    permutations = permutation_check(test)
    permutations.to_csv(HERE / "rf_permutation.csv", index=False)
    print(permutations.groupby("group").mean().to_string())
