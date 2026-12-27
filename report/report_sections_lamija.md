# Random Forest and the effect of the validation split

**How well does a Random Forest recognise beats from an unfamiliar recording?** With the same settings and the same 50,969 beats, macro F1 fell from **0.903** when we split individual beats at random to **0.484** when we held out entire recordings. Fusion beats showed the largest change. A single recording accounted for 327 of the 331 fusion beats the forest found in the random split.

## Random Forest methodology

We used the 22 training recordings in DS1 for both experiments. Each beat belongs to one of four groups, N (normal and related), S (supraventricular ectopic), V (ventricular ectopic) or F (fusion). DS2 was outside the scope of this analysis.

We described each beat with 43 features. We centred the 234 samples from the MLII lead by subtracting their mean and averaged consecutive blocks of six samples to obtain 39 values. The four remaining features describe timing. We used the intervals before and after the beat and divided each by the mean of up to 20 earlier intervals in the same recording to obtain two relative intervals. Since the next beat must be known, this evaluation assumes an annotated recording available for offline analysis.

Each forest averaged the class probabilities from 40 trees. For each tree, we drew a bootstrap sample of 65% of the training rows and used class weights inversely proportional to the class frequencies in that sample. Each node considered the square root of the feature count, rounded down, and each leaf required at least four examples. We used seed 42 throughout. The [shared Python module](../notebooks/random_forest_features.py) defines the features and the model.

## Selecting the tree depth

In [notebook 03](../notebooks/03_random_forest.ipynb), we compared depths 8 and 16 on the same four folds. We kept complete recordings together so each validation record was absent from training. Macro F1 gives each class equal weight. We calculated it separately in each fold, then averaged the four scores.

| Maximum depth | Mean macro F1 | Standard deviation | Mean S recall |
|---|---:|---:|---:|
| **8** | **0.499** | 0.105 | **49.2%** |
| 16 | 0.476 | 0.072 | 25.5% |

We chose depth 8 and refitted the forest on all of DS1. The shallower forest also recognised a larger fraction of S beats. The difference in mean macro F1 was small relative to the variation between folds, so we treat the choice as specific to this experiment.

[Depth selection results](results_random_forest_cv.csv)

## Comparing two ways to split the same beats

[Notebook 04](../notebooks/04_split_comparison.ipynb) asks a separate question. We fixed the maximum depth at **12** for both protocols to keep the model settings constant. We made one prediction per beat while that beat was held out and pooled all four folds before scoring.

- **Random by beat.** We shuffled the beats and kept class proportions similar across folds. Every fold included beats from all 22 records on both sides of the split.
- **Grouped by record.** We held out five or six complete records at a time. No recording appeared on both sides of a fold.

| Measure | Random by beat | Grouped by record |
|---|---:|---:|
| Macro F1 | 0.903 | 0.484 |
| N recall | 45,359 / 45,824 (99.0%) | 43,117 / 45,824 (94.1%) |
| S recall | 850 / 943 (90.1%) | 245 / 943 (26.0%) |
| V recall | 3,691 / 3,788 (97.4%) | 3,221 / 3,788 (85.0%) |
| F recall | 331 / 414 (80.0%) | 0 / 414 (0.0%) |

![Recall by class for random and grouped validation](figures/rf_split_by_class.png)

### Why record 208 matters

Record 208 contains **372 of the 414 fusion beats** in DS1. In the random split, the forest identified 327 of those 372 beats (87.9%). Across the other recordings it identified only 4 of 42 (9.5%). The overall recall of 80.0% hides this difference.

In grouped fold 4, records 208 and 205 together accounted for 383 validation fusion beats. That left just 31 fusion beats for training, compared with 397 to 409 in the other three folds. Class weighting gives those 31 beats more influence, but it cannot supply examples of the patterns missing from training.

![Fusion recall for record 208 and other records, with the number of fusion beats available for training in each grouped fold](figures/rf_fusion_folds.png)

The two protocols change several things at once. With a random split, a model can see similar beats from the same recording, and neighbouring examples can share signal samples or timing history. Holding out whole records also changes which rhythms are represented in training. We cannot assign the entire score difference to any one factor. The [methodology audit](../notebooks/08_methodology_audit.ipynb) examines this further by holding out time blocks and removing overlapping context.

[Split scores](results_rf_split_comparison.csv) · [Recall by class](results_rf_split_by_class.csv) · [Fusion beats by record](results_rf_fusion_by_record.csv)

## Error analysis for the selected forest

We returned to **depth 8** and pooled its predictions from the four grouped validation folds. Each beat was scored by a forest that had never seen its recording. The pooled macro F1 was **0.491**. This differs from the 0.499 used for selection because we calculated F1 after adding the fold counts together. Since these folds also informed the choice of depth, the results describe validation errors and cannot serve as an independent final test.

| True class | Beats | Correct | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| N | 45,824 | 41,919 | 98.1% | 91.5% | 0.947 |
| S | 943 | 424 | 20.9% | 45.0% | 0.285 |
| V | 3,788 | 3,245 | 63.8% | 85.7% | 0.732 |
| F | 414 | 0 | 0.0% | 0.0% | 0.000 |

![Counts and percentages by reference and predicted class for the selected Random Forest](figures/rf_confusion_matrix.png)

**Which mistakes were most common?** Of 5,381 errors, 3,905 (72.6%) involved a true N beat. The largest single group was N classified as V (1,468 beats). The model also labelled 1,400 N beats as S, which helps explain why only 20.9% of its S predictions were correct.

**Which class was hardest to recognise?** The forest labelled 186 true F beats as N, 149 as V and 79 as S. It also made 1,134 false F predictions. Record 207 alone accounted for 777 of them even though it contained no true F beats. Most actual fusion beats and most false fusion predictions therefore came from different recordings.

![Four real ECG windows showing the most frequent mistake within each true class](figures/rf_misclassified_beats.png)

For each reference class we took its most frequent wrong prediction and selected the actual waveform closest to that group's pointwise median. The dashed line marks the annotation. These examples show what the errors look like. The model also uses timing information that extends beyond the plotted window.

[Per-class metrics](results_rf_class_metrics.csv) · [Confusion counts](results_rf_confusion_matrix.csv) · [Mistake types](results_rf_mistakes.csv) · [Errors by record](results_rf_errors_by_record.csv)

## What the results mean

For the question of how well the forest handles a new recording, grouped validation gives the more relevant estimate. The random split describes what happens when the model already knows other beats from the same records. Reporting the counts by record alongside macro F1 makes the limits of the fusion result clear. A useful next step would be to evaluate more recordings containing fusion beats, so that one record has less influence on the estimate.
