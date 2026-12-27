"""Evaluate an S-preserving decision rule on grouped DS1 folds. No DS2 scoring here."""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "notebooks"))
from random_forest_features import CLASSES, load_ds1, make_features, make_forest, N_SPLITS, SEED
from ecg_context import context_features
from train_context import DS1, fit_model, METADATA

LABELS = np.array(CLASSES)
NON_S = np.array([c for c in CLASSES if c != "S"])
GRID = [(1.0, 0.5), (1.0, 1.0), (10.0, 0.5), (10.0, 1.0)]


def preserve(original, remaining):
    """Use the original classifier for S versus other. Never consult reference annotations."""
    original, remaining = np.asarray(original), np.asarray(remaining)
    if original.ndim != 1 or original.shape != remaining.shape:
        raise ValueError("Expected paired, one-dimensional predictions")
    if not np.isin(original, LABELS).all() or not np.isin(remaining, NON_S).all():
        raise ValueError("Unexpected class in the first or second stage")
    return np.where(original == "S", "S", remaining)


def non_s_trees(scores):
    """Choose between N, V and F with the frozen context model's scores in CLASSES order."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] != len(CLASSES) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per class and beat")
    return NON_S[scores[:, LABELS != "S"].argmax(axis=1)]


def svm_stage(X, y, c, power):
    # Form the record-level features before removing S rows from the specialist's fit.
    keep = y != "S"
    classes, counts = np.unique(y[keep], return_counts=True)
    if set(classes) != set(NON_S):
        raise ValueError("A class is missing in the training fold")
    weights = (keep.sum() / (len(classes) * counts)) ** power
    weights /= np.average(weights, weights=counts)
    model = make_pipeline(
        StandardScaler(),
        SVC(
            C=c,
            kernel="rbf",
            gamma="scale",
            class_weight=dict(zip(classes, weights)),
            cache_size=384,
        ),
    )
    return model.fit(X.loc[keep], y[keep])


def first_stage(family, X, y):
    # Recreate the original notebook estimators on the fitting records of each fold.
    if family == "svm":
        return make_pipeline(
            StandardScaler(), SVC(C=10.0, class_weight="balanced", cache_size=384)
        ).fit(X, y)
    if family == "rf":
        return make_forest(8).fit(X, y)
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=2,
    )
    ids = np.array([CLASSES.index(v) for v in y])
    weights = len(ids) / (4 * np.bincount(ids)[ids])
    return model.fit(X, ids, sample_weight=weights / weights.mean())


def fold_predict(family, fit, valid, base, context, y, params):
    f = base.iloc[fit]
    v = base.iloc[valid]
    original = first_stage(family, f, y[fit]).predict(v)
    if family == "xgb":
        original = LABELS[original]
    results = {"original": original}
    if family == "svm":
        for c, power in GRID:
            model = svm_stage(context.iloc[fit], y[fit], c, power)
            results[(c, power)] = preserve(original, model.predict(context.iloc[valid]))
    else:
        setting = params[family]
        ids = np.array([CLASSES.index(label) for label in y[fit]])
        model = fit_model(
            family, setting["depth"], setting["trees"], setting["power"], context.iloc[fit], ids
        )
        scores = model.predict_proba(context.iloc[valid])
        results["context"] = LABELS[scores.argmax(1)]
        results["preserved"] = preserve(original, non_s_trees(scores))
    return results


def summarize(pred, y, folds):
    rows = []

    def macro(a, b):
        return f1_score(a, b, labels=CLASSES, average="macro", zero_division=0)

    for key, yp in pred.items():
        per_fold = [macro(y[ix], yp[ix]) for _, ix in folds]
        recall = recall_score(y, yp, labels=CLASSES, average=None, zero_division=0)
        c, power = key if isinstance(key, tuple) else (np.nan, np.nan)
        rows.append(
            dict(
                variant="preserved" if isinstance(key, tuple) else key,
                C=c,
                power=power,
                accuracy=np.mean(yp == y),
                mean_macro_f1=np.mean(per_fold),
                pooled_macro_f1=macro(y, yp),
                **{f"fold_{i}": v for i, v in enumerate(per_fold, 1)},
                **{f"recall_{k}": v for k, v in zip(CLASSES, recall)},
            )
        )
        if key != "context":
            np.testing.assert_array_equal(yp == "S", pred["original"] == "S")
    return pd.DataFrame(rows)


def train():
    df = load_ds1(PROJECT)
    groups = df.record.to_numpy()
    if sorted(df.record.unique()) != DS1 or len(df) != 50969:
        raise ValueError("Unexpected DS1 split")
    y = df.label.to_numpy()
    inputs = df.drop(columns=["set", "label"])
    base = make_features(inputs)
    context = context_features(inputs)
    folds = list(GroupKFold(N_SPLITS).split(base, y, groups))
    meta = json.loads((PROJECT / "models" / METADATA).read_text())
    for fold, (fit, valid) in enumerate(folds):
        if set(groups[fit]) & set(groups[valid]) or set(groups[valid]) != set(
            meta["validation_records"][fold]
        ):
            raise ValueError("Unexpected validation split")
    tables = []
    for family in ("svm", "rf", "xgb"):
        print("Validating", family, flush=True)
        results = Parallel(n_jobs=3 if family == "svm" else 2, prefer="threads")(
            delayed(fold_predict)(family, fit, valid, base, context, y, meta["models"])
            for fit, valid in folds
        )
        oof = {key: np.full(len(y), "?", dtype="U1") for key in results[0]}
        for (_, ix), values in zip(folds, results):
            for key, pred in values.items():
                oof[key][ix] = pred
        table = summarize(oof, y, folds)
        table.insert(0, "model", family)
        table["selected"] = False
        candidates = table[table.variant == "preserved"]
        idx = candidates.mean_macro_f1.idxmax()
        table.loc[idx, "selected"] = True
        print(table.round(4).to_string(index=False), flush=True)
        tables.append(table)
        if family == "svm":
            best = table.loc[idx]
            model = svm_stage(context, y, best.C, best.power)
            dest = HERE / "svm_nvf_ds1.joblib"
            joblib.dump(model, dest, compress=3)
            check = context.iloc[::53]
            np.testing.assert_array_equal(model.predict(check), joblib.load(dest).predict(check))
    pd.concat(tables, ignore_index=True).to_csv(HERE / "grouped_validation.csv", index=False)


if __name__ == "__main__":
    train()
