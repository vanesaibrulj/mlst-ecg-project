"""Feature preparation shared by the Random Forest and split notebooks."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


CLASSES = ["N", "S", "V", "F"]
SEED = 42
N_SPLITS = 4
SIGNAL_COLUMNS = [f"x{i}" for i in range(234)]
RR_COLUMNS = ["rr_prev", "rr_next"]
BEAT_COLUMNS = ["record", "set", "label", *RR_COLUMNS, *SIGNAL_COLUMNS]


def load_ds1(project_dir):
    """Read the prepared CSV and keep its DS1 rows in their original order."""
    path = Path(project_dir) / "data" / "processed" / "beats.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Run 01_data_processing.ipynb to create {path}")
    dtypes = {column: "float32" for column in RR_COLUMNS + SIGNAL_COLUMNS}
    dtypes["record"] = str
    chunks = pd.read_csv(path, usecols=BEAT_COLUMNS, dtype=dtypes, chunksize=15000)
    train = pd.concat([chunk.loc[chunk["set"].eq("train")] for chunk in chunks], ignore_index=True)
    if train["record"].nunique() < N_SPLITS or set(train["label"]) != set(CLASSES):
        raise ValueError("Expected DS1 with at least four records and all four beat classes")
    return train


def make_features(beats):
    """Transform beats ordered by time within each record into model inputs."""
    rr = beats[RR_COLUMNS].astype("float32")
    earlier_rr = beats.groupby("record", sort=False)["rr_prev"].transform(
        lambda intervals: intervals.shift().rolling(20, min_periods=1).mean()
    )
    reference = earlier_rr.where(earlier_rr.gt(0), rr["rr_prev"])
    reference = reference.where(reference.gt(0), 1.0).astype("float32")
    relative_rr = rr.div(reference, axis=0).add_suffix("_relative")

    signal = beats[SIGNAL_COLUMNS].to_numpy(dtype="float32")
    centered_signal = signal - signal.mean(axis=1, keepdims=True)
    blocks = centered_signal.reshape(-1, 39, 6).mean(axis=2)
    morphology = pd.DataFrame(blocks, index=beats.index, columns=[f"mlii_mean_{i:02d}" for i in range(39)])
    return pd.concat([rr, relative_rr, morphology], axis=1)


def make_forest(max_depth):
    return RandomForestClassifier(
        n_estimators=40,
        max_depth=max_depth,
        min_samples_leaf=4,
        max_features="sqrt",
        max_samples=0.65,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=1,
    )
