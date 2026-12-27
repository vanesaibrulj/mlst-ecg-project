"""Unlabelled, recording-relative ECG features for the offline classifier.

Pass complete recordings with rows in the order produced by notebook 01. No fitted
reference, class label, record number or recording-level statistics cross records.
"""

import numpy as np
import pandas as pd

from random_forest_features import RR_COLUMNS, SIGNAL_COLUMNS


def _shift(values, offset):
    """Use the nearest endpoint if a neighbouring interval is unavailable."""
    return values[np.clip(np.arange(len(values)) + offset, 0, len(values) - 1)]


def _timing(before, after):
    # Each interval occurs once in this series. Include the last beat's following interval.
    rr = np.r_[before, after[-1]]
    local = pd.Series(rr).rolling(21, center=True, min_periods=1)
    reference = local.median().to_numpy()[:-1]
    spread = (local.quantile(0.75) - local.quantile(0.25)).to_numpy()[:-1]
    high = local.quantile(0.9).to_numpy()[:-1]
    prev = _shift(before, -1)
    following = _shift(after, 1)
    return {
        "rr_ratio": before / after,
        "rr_ratio_prev": before / prev,
        "rr_ratio_following": after / following,
        "rr_previous_relative": prev / reference,
        "rr_following_relative": following / reference,
        "rr_before_relative": before / reference,
        "rr_after_relative": after / reference,
        "rr_pair_relative": (before + after) / (2 * reference),
        "rr_before_record": before / np.median(rr),
        "rr_after_record": after / np.median(rr),
        "rr_early": (before - reference) / (0.02 + spread),
        "rr_late": (after - reference) / (0.02 + spread),
        "rr_before_upper": before / high,
        "rr_pair_ratio": (before + after) / (prev + following),
    }


def _rhythm(before, after):
    # Compare the two central intervals to their ten neighbours on each side.
    previous = np.stack([_shift(before, -i) for i in range(1, 11)], axis=1)
    following = np.stack([_shift(after, i) for i in range(1, 11)], axis=1)
    neighbors = np.hstack([previous, following])
    delta = np.abs(np.hstack([np.diff(previous), np.diff(following)]))
    abschange = np.abs(after - before)
    # A small floor in seconds keeps ratios finite during nearly constant rhythms.
    spread = np.median(delta, axis=1) + 0.015
    median = np.median(neighbors, axis=1)
    q75 = np.quantile(neighbors, 0.75, axis=1)
    pace = np.median(np.r_[before, after[-1]])
    return {
        "change_z": (after - before) / spread,
        "change_rarity": (delta < abschange[:, None]).mean(axis=1),
        "typical_change": spread / median,
        "before_z": (before - median) / spread,
        "pair_z": (after + before - 2 * median) / spread,
        "before_robust": before / q75,
        "after_robust": after / q75,
        "previous_early": before / np.median(previous, axis=1),
        "following_early": after / np.median(following, axis=1),
        "before_outlier": (neighbors < before[:, None]).mean(axis=1),
        "after_outlier": (neighbors < after[:, None]).mean(axis=1),
        "repeat2": np.abs(before - _shift(before, -2)) / median,
        "repeat3": np.abs(before - _shift(before, -3)) / median,
        "pace_pair": (before + after) / (2 * pace),
    }


def _unit(wave):
    centered = wave - wave.mean(axis=1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-6)


def _alignment(wave, template, start, stop, radius):
    """Correlate each beat against small shifts of a recording's reference waveform."""
    unit = _unit(wave[:, start:stop])
    return np.stack(
        [
            np.sum(unit * _unit(template[:, start + offset : stop + offset]), axis=1)
            for offset in range(-radius, radius + 1)
        ]
    )


def _morphology(wave):
    template = np.median(wave, axis=0, keepdims=True)
    qrs = wave[:, 65:120]
    amplitude = np.ptp(qrs, axis=1)
    delta = np.diff(wave, axis=1)
    slope = np.max(np.abs(delta[:, 65:119]), axis=1)
    # Width proxy in samples between 5% and 95% of cumulative squared slope.
    energy = np.cumsum(delta[:, 55:130] ** 2, axis=1)
    energy /= np.maximum(energy[:, -1:], 1e-6)
    width = np.argmax(energy >= 0.95, axis=1) - np.argmax(energy >= 0.05, axis=1)
    return {
        "qrs_template_corr": _alignment(wave, template, 65, 120, 5).max(axis=0),
        "qrs_amplitude_relative": amplitude / max(np.median(amplitude), 0.01),
        "qrs_slope_relative": slope / max(np.median(slope), 0.01),
        "full_template_corr": _alignment(wave, template, 15, 210, 5).max(axis=0),
        "qrs_width_relative": width / max(np.median(width), 1),
    }


def _relative_shape(wave, before):
    # A second template uses beats that follow an interval of at least median length.
    template = np.median(wave[before >= np.median(before)], axis=0, keepdims=True)
    score = _alignment(wave, template, 62, 125, 6)
    offsets = score.argmax(axis=0) - 6
    aligned = wave[np.arange(len(wave))[:, None], np.arange(10, 220) - offsets[:, None]]
    diff = aligned - template[:, 10:220]
    features = {}
    # The beat annotation is at sample 90. Crop both ends to allow shifts without padding.
    windows = {
        "pre": (10, 55),
        "lead": (55, 80),
        "peak": (80, 108),
        "post": (108, 147),
        "tail": (147, 210),
        "beat": (45, 180),
    }
    for name, (start, stop) in windows.items():
        error = np.std(diff[:, start - 10 : stop - 10], axis=1)
        features[name + "_diff"] = error / (0.014 + np.median(error))
    a, b = windows["beat"]
    corr = 1 - np.sum(_unit(aligned[:, a - 10 : b - 10]) * _unit(template[:, a:b]), axis=1)
    features["beat_dist"] = corr / (0.01 + np.median(corr))
    features["beat_corr"] = 1 - corr
    features["template_similarity"] = score.max(axis=0)
    features["lead_lag"] = features["post_diff"] / (0.2 + features["lead_diff"])
    features["post_tail"] = features["tail_diff"] / (0.2 + features["post_diff"])
    features["peak_tail"] = features["tail_diff"] / (0.2 + features["peak_diff"])
    features["shift_samples"] = np.abs(offsets)
    return features


def context_features(beats):
    """Calculate 46 features per beat, preserving the original row order and index."""
    if beats.empty or beats["record"].isna().any() or not beats.index.is_unique:
        raise ValueError("Expected complete recordings and a unique row index.")
    parts = []
    for _, rows in beats.groupby("record", sort=False, observed=True):
        rr = rows[RR_COLUMNS].to_numpy(dtype=np.float32)
        wave = rows[SIGNAL_COLUMNS].to_numpy(dtype=np.float32)
        if (rr <= 0).any() or not np.isfinite(rr).all() or not np.isfinite(wave).all():
            raise ValueError("Expected positive RR intervals and finite waveform samples.")
        wave = wave - wave.mean(axis=1, keepdims=True)
        features = {
            **_timing(*rr.T),
            **_morphology(wave),
            **_rhythm(*rr.T),
            **_relative_shape(wave, rr[:, 0]),
        }
        parts.append(pd.DataFrame(features, index=rows.index, dtype=np.float32))
    return pd.concat(parts).loc[beats.index]
