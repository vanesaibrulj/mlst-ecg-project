# Detecting supraventricular beats with a separate classifier

The [two-stage Random Forest](../s_preserving/README.md) kept every S prediction from the original forest. That also kept its 2,328 false alarms. This experiment checks whether a separate S classifier can reduce false alarms while maintaining S recall, accuracy and macro F1.

In **ECG Comparison**, open **Performance** and choose **Random Forest · S specialist**. Compare it with **Random Forest · two-stage**. Switch from **All 21 records** to the current recording to see how the result varies. The Explorer also includes the specialist and compares it with the original forest.

## How it works

1. Use the two existing forests to obtain the original S decision and the best alternative among N, V and F. Keep every V or F prediction already made by the two-stage model.
2. Train a [binary XGBoost classifier](specialist.py) on S versus all other classes. It uses 46 recording-context features and eight more describing nearby beat intervals, variability and timing. The new features use up to 12 intervals on either side. Each recording is processed separately. Labels, recording IDs and split membership are excluded from the feature matrix.
3. Confirm an original S call at a score of at least 0.10, or change an N call to S at 0.90. If an S call is rejected, use the alternative from the context forest.
4. A rhythm rule can also call S on eligible beats. Within one recording, split preceding RR intervals into two groups using their medians. Each group must contain at least 10% of the beats. The longer median must be at least 1.5 times the shorter one, and the shorter group's interquartile range must be at most 25% of its median. If the original forest predicts S for more than half the faster group and less than 10% of the slower group, extend the S call to eligible beats in the faster group. This can recover sustained runs and can also propagate false alarms.

The [decision code](specialist.py) combines these signals as follows.

```python
eligible = (first == "S") | (other == "N")
cutoff = np.where(first == "S", confirm, promote)
return np.where(eligible & ((scores >= cutoff) | rhythm), "S", other)
```

## Selecting thresholds

[Training](train.py) refits both forests and the binary classifier in each of four DS1 folds, keeping complete recordings together. Each candidate must match or exceed baseline S precision, S recall, accuracy and macro F1 in **every fold**. Pooled S recall must reach at least 70% and match or exceed the baseline. Among eligible pairs, choose the highest pooled S precision, breaking ties by macro F1. Refit the detector on all 50,969 DS1 beats.

On [pooled DS1 validation predictions](validation.csv), precision rose from 20.9% to 54.3% and recall rose from 45.0% to 76.8%. These folds were used for selection. [Settings](settings.json) lists the groups and features. [Thresholds](thresholds.csv) records every pair evaluated.

## Results and limits

[Evaluation](evaluate_s.py) uses the same 47,527 beats from 21 DS2 recordings as the comparison viewer. It excludes 202 because the same patient contributed 201 to DS1. It checks that beat order, annotations and all two-stage predictions match the saved reference experiment.

| Method | S precision | S recall | Accuracy | Macro F1 | False S calls | Missed S |
|---|---:|---:|---:|---:|---:|---:|
| Two-stage forest | 34.3% | 68.3% | 92.8% | 0.680 | 2,328 | 565 |
| Two thresholds without the rhythm rule | 29.8% | 16.9% | 94.3% | 0.626 | 709 | 1,480 |
| Earlier single threshold of 0.88 with the rule | 67.1% | 92.8% | 96.9% | 0.772 | 810 | 128 |
| **Selected two thresholds with the rule** | **59.3%** | **95.5%** | **96.3%** | **0.758** | **1,167** | **80** |

The earlier single threshold scored higher on several pooled DS2 metrics but reduced S recall in DS1 fold 3. The selected version meets the per-fold criteria. On DS2, V recall rose from 93.7% to 97.5% and F recall remained at 25.3%.

**The gain depends heavily on the rhythm rule and on one recording.** Record 232 contains 1,381 of 1,781 S beats. Correct S calls there increased from 879 to 1,378. Across the other 20 recordings they fell from 337 to 323 out of 400 (84.25% to 80.75%). On record 200, correct S calls fell from 28 to 8 out of 30, while false alarms fell from 145 to 21. On 222, the specialist produced 733 false alarms.

Previous DS2 results, including runs on 232, influenced the design. We also inspected the first single-threshold result before refining the selection criteria. Threshold fitting used DS1 only. These comparisons are exploratory and require fresh patients for independent confirmation. Both the future intervals and the recording-wide rule require offline processing. This project uses annotated beats for coursework.

## Reproduce

Use the [project environment](../README.md#run-locally), notebook 01 data, saved forests in `models/` and [two-stage predictions](../s_preserving/beat_predictions.csv). Run from the project root. The first two commands regenerate the saved classifier, evaluation tables and fingerprints. Skip them to build the viewers from the saved predictions.

```bash
python s_specialist/train.py
python s_specialist/evaluate_s.py
python s_preserving/build_comparison.py
python demo/build_viewer.py
python -m unittest discover -s s_specialist
python -m unittest discover -s s_preserving
```

[Overall results](results.csv) · [Per-record results](by_record.csv) · [Predictions](predictions.csv) · [File fingerprints](model_ids.json)
