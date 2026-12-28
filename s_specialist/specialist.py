"""Offline S versus rest classifier. No record ID, reference label or split is a feature."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "notebooks"))
from ecg_context import context_features
from random_forest_features import CLASSES, SEED, make_features

LABELS = np.array(CLASSES)


def features(rows):
    if "label" in rows or "set" in rows:
        raise ValueError("Pass only unlabelled signals and intervals grouped by recording.")
    context = context_features(rows)
    # Variability on either side helps separate isolated short beats from irregular runs.
    parts = []
    for _, part in rows.groupby("record", sort=False):
        rr = part.rr_prev.to_numpy(dtype=float)
        before = np.lib.stride_tricks.sliding_window_view(np.pad(rr, (12, 0), mode="edge"), 13)[
            :, :-1
        ]
        after = np.lib.stride_tricks.sliding_window_view(np.pad(rr, (0, 13), mode="edge"), 14)[
            :, 2:
        ]
        extra = {}
        for name, side in [("prior", before), ("later", after)]:
            ref = np.median(side, axis=1)
            extra[name + "_irregularity"] = np.median(np.abs(np.diff(side)), axis=1) / ref
            extra[name + "_short"] = rr / np.quantile(side, 0.9, axis=1)
            extra[name + "_scatter"] = np.std(side, axis=1) / ref
        neighbors = np.column_stack([before, after])
        extra["coupling"] = np.mean(np.abs(neighbors / rr[:, None] - 1) < 0.05, axis=1)
        extra["pair_balance"] = (rr + part.rr_next.to_numpy()) / (2 * np.median(before, axis=1))
        parts.append(pd.DataFrame(extra, index=part.index))
    return context, pd.concat([context, pd.concat(parts).loc[rows.index].astype("float32")], axis=1)


def train_binary(x, truth):
    y = truth == "S"
    weight = np.sqrt((~y).sum() / y.sum())
    return XGBClassifier(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight=5,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=weight,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        reg_lambda=3,
        random_state=SEED,
        n_jobs=3,
    ).fit(x, y.astype(int))


def non_s(scores):
    return LABELS[[0, 2, 3]][scores[:, [0, 2, 3]].argmax(axis=1)]


def metrics(y, pred):
    counts = np.array([[np.sum((y == a) & (pred == b)) for b in CLASSES] for a in CLASSES])
    n = counts.sum(axis=1)
    calls = counts.sum(axis=0)
    hit = counts.diagonal()
    return dict(
        beats=len(y),
        accuracy=hit.sum() / len(y),
        macro_f1=(2 * hit / np.maximum(1, n + calls)).mean(),
        S_precision=hit[1] / max(1, calls[1]),
        S_recall=hit[1] / max(1, n[1]),
        S_correct=hit[1],
        S_false_positive=calls[1] - hit[1],
        S_missed=n[1] - hit[1],
        V_recall=hit[2] / max(1, n[2]),
        F_recall=hit[3] / max(1, n[3]),
    )


def rhythm_consensus(inputs, first):
    """Propose S for a distinct faster rhythm supported by the original forest.

    Unsupervised two-median partitioning per recording. This exploratory rule
    addresses runs that look normal relative to their immediate neighbours.
    """
    mask = np.zeros(len(inputs), bool)
    for ix in inputs.groupby("record", sort=False).indices.values():
        rr = inputs.rr_prev.to_numpy()[ix]
        fast, slow = np.quantile(rr, [0.1, 0.9])
        for _ in range(20):
            short = rr < (fast + slow) / 2
            if min(short.mean(), 1 - short.mean()) < 0.1:
                break
            centers = np.median(rr[short]), np.median(rr[~short])
            if centers == (fast, slow):
                # Avoid propagating scattered false calls in irregular rhythms.
                q1, q3 = np.quantile(rr[short], [0.25, 0.75])
                votes = first[ix] == "S"
                if (
                    slow >= 1.5 * fast
                    and q3 - q1 <= 0.25 * fast
                    and votes[short].mean() > 0.5
                    and votes[~short].mean() < 0.1
                ):
                    mask[ix] = short
                break
            fast, slow = centers
    return mask


def combine(first, other, scores, rhythm, confirm, promote):
    """Never turn a baseline V or F prediction into S."""
    if not (len(first) == len(other) == len(scores) == len(rhythm)):
        raise ValueError("Misaligned decision inputs")
    if not np.isfinite(scores).all() or not 0 <= confirm <= promote < 1:
        raise ValueError("Invalid scores or threshold")
    eligible = (first == "S") | (other == "N")
    cutoff = np.where(first == "S", confirm, promote)
    return np.where(eligible & ((scores >= cutoff) | rhythm), "S", other)
