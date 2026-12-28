"""Fit and select a binary S detector on recording-disjoint DS1 folds only."""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from specialist import ROOT, HERE, LABELS, features, make_features, train_binary, non_s, metrics
from random_forest_features import load_ds1, make_forest, N_SPLITS
from train_context import DS1, fit_model


def validation():
    train = load_ds1(ROOT)
    if sorted(train.record.unique()) != DS1:
        raise ValueError("Expected the 22 DS1 records")
    inputs = train.drop(columns=["label", "set"])
    context, x = features(inputs)
    original = make_features(inputs)
    y = train.label.to_numpy()
    encoded = (y[:, None] == LABELS).argmax(axis=1)
    results = train[["record", "label", "rr_prev", "rr_next"]].copy()
    for i, (fit, valid) in enumerate(GroupKFold(N_SPLITS).split(x, y, inputs.record), 1):
        print("DS1 fold", i, flush=True)
        forest = make_forest(8).fit(original.iloc[fit], y[fit])
        second = fit_model("rf", 9, 72, 1.0, context.iloc[fit], encoded[fit])
        detector = train_binary(x.iloc[fit], y[fit])
        results.loc[valid, "fold"] = i
        results.loc[valid, "first"] = forest.predict(original.iloc[valid])
        results.loc[valid, "other"] = non_s(second.predict_proba(context.iloc[valid]))
        results.loc[valid, "score"] = detector.predict_proba(x.iloc[valid])[:, 1]
    if results.isna().any().any():
        raise RuntimeError("Missing out-of-fold predictions")
    return results, x, y


def select(results, x, y):
    from specialist import rhythm_consensus, combine

    first, other = results["first"].to_numpy(), results.other.to_numpy()
    anchor = np.where(first == "S", "S", other)
    base = metrics(y, anchor)
    rhythm = rhythm_consensus(results[["record", "rr_prev"]], first)
    scores = results.score.to_numpy()
    # Use a lower bar to confirm a prior S call than to overturn a prior N.
    # Require no loss on any held-out fold, not just on the pooled beats.
    folds = [(results.fold == f).to_numpy() for f in range(1, N_SPLITS + 1)]
    references = [metrics(y[ix], anchor[ix]) for ix in folds]
    constrained = ("S_recall", "S_precision", "accuracy", "macro_f1")
    records = []
    for confirm in (
        0,
        0.001,
        0.002,
        0.003,
        0.005,
        0.01,
        0.02,
        0.03,
        0.04,
        0.05,
        0.075,
        0.10,
        0.15,
        0.20,
    ):
        for promote in np.arange(5, 100, 5) / 100:
            if confirm >= promote:
                continue
            pred = combine(first, other, scores, rhythm, confirm, promote)
            pooled = metrics(y, pred)
            checks = [metrics(y[ix], pred[ix]) for ix in folds]
            passed = all(
                cur[k] >= ref[k] for cur, ref in zip(checks, references) for k in constrained
            )
            records.append(dict(confirm=confirm, promote=promote, all_folds_pass=passed, **pooled))
    grid = pd.DataFrame(records)
    eligible = grid.loc[
        grid.all_folds_pass
        & (grid.S_recall >= max(0.70, base["S_recall"]))
        & (grid.S_precision > base["S_precision"])
        & (grid.accuracy >= base["accuracy"])
        & (grid.macro_f1 >= base["macro_f1"])
    ]
    if eligible.empty:
        raise RuntimeError("No thresholds passed the validation constraints")
    best = eligible.sort_values(["S_precision", "macro_f1"], ascending=False).iloc[0]
    confirm, promote = float(best.confirm), float(best.promote)
    grid["selected"] = grid.index == best.name
    grid.to_csv(HERE / "thresholds.csv", index=False)
    pred = combine(first, other, scores, rhythm, confirm, promote)
    comparisons = []
    for fold in [0, 1, 2, 3, 4]:
        ix = (results.fold == fold).to_numpy() if fold else np.ones(len(y), bool)
        for name, variant in [("rf_keep", anchor), ("rf_specialist", pred)]:
            comparisons.append(
                dict(
                    fold=fold or "pooled",
                    model=name,
                    rhythm_candidates=int(rhythm[ix].sum()),
                    **metrics(y[ix], variant[ix])
                )
            )
    pd.DataFrame(comparisons).to_csv(HERE / "validation.csv", index=False)
    print(best, flush=True)
    model = train_binary(x, y)
    model.save_model(HERE / "binary_s.json")
    config = dict(
        confirm=confirm,
        promote=promote,
        training_records=DS1,
        features=list(x),
        validation_records={
            str(f): sorted(results.loc[results.fold == f, "record"].unique()) for f in range(1, 5)
        },
    )
    (HERE / "settings.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    select(*validation())
