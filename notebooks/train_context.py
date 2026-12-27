"""Select and refit two context models using DS1 only. Run from the project root."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from ecg_context import context_features
from random_forest_features import CLASSES, N_SPLITS, SEED, load_ds1

ROOT = Path(__file__).resolve().parents[1]
DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
LABELS = np.arange(len(CLASSES))
# Each candidate specifies maximum depth, number of trees, and inverse-frequency exponent.
GRID = {
    "rf": [(7, 96, 0.75), (7, 96, 1.0), (9, 96, 0.75), (9, 72, 1.0), (10, 72, 0.5), (11, 96, 1.0)],
    "xgb": [
        (2, 180, 0.75),
        (2, 180, 1.0),
        (3, 140, 0.5),
        (3, 140, 0.75),
        (3, 140, 1.0),
        (4, 160, 1.0),
    ],
}
FILES = {"rf": "context_rf_ds1.joblib", "xgb": "context_xgb_ds1.json"}
METADATA = "context_ds1_metadata.json"


def fit_model(family, depth, trees, power, X, y):
    # Every fold estimates weights from its fitting labels only.
    counts = np.bincount(y, minlength=len(CLASSES))
    if not np.all(counts):
        raise ValueError("Training fold is missing a class")
    weights = (1 / counts[y]) ** power
    params = dict(max_depth=depth, n_estimators=trees, random_state=SEED, n_jobs=3)
    if family == "rf":
        model = RandomForestClassifier(
            **params, min_samples_leaf=4, max_features="sqrt", max_samples=0.70
        )
    else:
        model = XGBClassifier(
            **params,
            learning_rate=0.06,
            min_child_weight=4,
            colsample_bytree=0.8,
            subsample=0.8,
            reg_lambda=2,
            tree_method="hist",
            objective="multi:softprob",
        )
    return model.fit(X, y, sample_weight=weights / weights.mean())


def macro(y, pred):
    return f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)


def validate(X, y, groups):
    folds = list(GroupKFold(N_SPLITS).split(X, y, groups))
    for fit, valid in folds:
        if set(groups[fit]) & set(groups[valid]):
            raise ValueError("A recording crosses a validation boundary")
    rows = []
    for family, candidates in GRID.items():
        for depth, trees, power in candidates:
            heldout = np.full(len(y), -1, dtype=int)
            scores = []
            for fit, valid in folds:
                model = fit_model(family, depth, trees, power, X.iloc[fit], y[fit])
                heldout[valid] = model.predict(X.iloc[valid])
                scores.append(macro(y[valid], heldout[valid]))
            if np.any(heldout < 0):
                raise ValueError("Missing validation predictions")
            recall = recall_score(y, heldout, labels=LABELS, average=None, zero_division=0)
            rows.append(
                dict(
                    family=family,
                    depth=depth,
                    trees=trees,
                    power=power,
                    **{f"fold_{i}": v for i, v in enumerate(scores, 1)},
                    mean_macro_f1=np.mean(scores),
                    sd_macro_f1=np.std(scores),
                    pooled_macro_f1=macro(y, heldout),
                    accuracy=np.mean(y == heldout),
                    **{f"recall_{c}": v for c, v in zip(CLASSES, recall)},
                )
            )
            print(
                f"{family} depth {depth}, {trees} trees, power {power} | mean F1 {np.mean(scores):.4f}",
                flush=True,
            )
    table = pd.DataFrame(rows)
    table["selected"] = False
    for _, part in table.groupby("family"):
        # Avoid ranking near ties by tiny fold-mean differences. Some folds have only five F beats.
        close = part[part.mean_macro_f1 >= part.mean_macro_f1.max() - 0.005]
        table.loc[close.pooled_macro_f1.idxmax(), "selected"] = True
    return table, [[str(r) for r in np.unique(groups[valid])] for _, valid in folds]


def train():
    df = load_ds1(ROOT)
    if sorted(df.record.unique()) != DS1 or len(df) != 50969:
        raise ValueError("Expected 50,969 DS1 beats from the original 22 training records.")
    y = np.array([CLASSES.index(label) for label in df.label])
    # Grouped CV never divides a record. Features use only the input of that same record.
    X = context_features(df.drop(columns=["label", "set"]))
    table, folds = validate(X, y, df.record.to_numpy())
    output = ROOT / "models"
    output.mkdir(exist_ok=True)
    (ROOT / "report").mkdir(exist_ok=True)
    table.to_csv(ROOT / "report" / "results_context_cv.csv", index=False)
    meta = dict(
        classes=CLASSES,
        features=list(X),
        training_records=DS1,
        training_beats=len(df),
        validation_records=folds,
        seed=SEED,
        sklearn=sklearn.__version__,
        xgboost=xgboost.__version__,
        selection="Highest pooled macro F1 within 0.005 of best fold mean per family",
        models={},
    )
    for row in table.loc[table.selected].itertuples():
        model = fit_model(row.family, row.depth, row.trees, row.power, X, y)
        dest = output / FILES[row.family]
        if row.family == "rf":
            joblib.dump(model, dest, compress=3)
            restored = joblib.load(dest)
        else:
            model.save_model(dest)
            restored = XGBClassifier(n_jobs=3)
            restored.load_model(dest)
        np.testing.assert_array_equal(model.predict(X), restored.predict(X))
        meta["models"][row.family] = dict(
            filename=dest.name,
            depth=row.depth,
            trees=row.trees,
            power=row.power,
            mean_macro_f1=row.mean_macro_f1,
            pooled_macro_f1=row.pooled_macro_f1,
        )
        print(f"Refit and verified {dest.name} on DS1", flush=True)
    (output / METADATA).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    train()
