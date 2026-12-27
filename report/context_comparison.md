# Comparing ECG models with and without recording context

Both updated models made fewer errors overall and recognised a larger share of ventricular beats. They also missed many more supraventricular beats. **Random Forest had the highest macro F1 in this comparison. The original Random Forest detected the most S beats.** The viewer retains both versions.

## Results on the same 47,527 beats

All rows use the same 21 test recordings from DS2. Record 202 is excluded because its patient also appears in training record 201. N accounts for 42,159 beats (88.7%). Predicting N every time would score 88.7% accuracy and only 0.235 macro F1.

| Model | Errors | Accuracy | Macro F1 | Macro average precision | S recall | V recall | F recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest, original | 6,273 | 86.8% | 0.538 | 0.569 | **68.3%** | 90.9% | 11.1% |
| Random Forest, updated | **2,502** | **94.7%** | **0.614** | **0.626** | 11.1% | **97.9%** | 25.3% |
| XGBoost, original | 8,760 | 81.6% | 0.516 | 0.566 | 45.1% | 89.9% | **74.9%** |
| XGBoost, updated | 2,947 | 93.8% | 0.601 | 0.590 | 14.1% | 97.5% | 30.5% |
| SVM, unchanged | 10,387 | 78.1% | 0.492 | 0.510 | 62.8% | 89.8% | 5.7% |

Recall measures the share of reference beats in a class that the model identified. Macro F1 averages F1 across the four classes. Macro average precision averages the four one-vs-rest average precision scores, using class probabilities for the tree models and decision scores for SVM.

## Which predictions changed?

- **Random Forest** corrected 5,154 earlier errors and introduced 1,383 new ones. It identified 3,134 of 3,200 V beats, up from 2,908. Correct S classifications fell from 1,216 to 197 of 1,781.
- **XGBoost** corrected 7,156 earlier errors and introduced 1,343 new ones. It reduced false F predictions from 3,197 to 230. This raised F precision from 8.3% to 33.9%, while correct F classifications fell from 290 to 118 of 387.
- **Recording differences matter.** Each update reduced errors in 11 of 21 recordings. Record 232 contains 1,381 of the 1,781 S beats. Updated Random Forest found only 3 of those 1,381, compared with 879 before. A waveform or rhythm that recurs often in a recording can resemble its reference pattern. We have not tested that explanation separately.

In the [viewer](../demo/README.md), start at record 200, beat 444. Both original tree models predicted S and both updates predict the reference class N. For a counterexample, choose updated XGBoost, open **Performance** for all records and select the **S row, N column**. Record 200, beat 295 shows a correct S prediction that changed to N.

## What changed in training?

The [feature extractor](../notebooks/ecg_context.py) computes 46 inputs within each complete recording. It compares the intervals before and after a beat with nearby intervals, aligns a beat with the recording's median waveforms and measures differences across sections of the trace. Neither labels nor record identifiers enter the models. The timing and template calculations use future samples, so the procedure requires an annotated offline recording.

The [training script](../notebooks/train_context.py) uses 50,969 DS1 beats from 22 people. We explored feature sets on DS1 and retained a compact set for both models. The final grid evaluates six configurations per model in four folds grouped by recording. Each fit estimates class weights from its training portion. Among settings within 0.005 of each model's best mean macro F1, we chose the highest pooled macro F1. This gives the combined predictions a role when some folds contain very few fusion beats. Both selected models used inverse class frequencies.

| Model | Trees | Maximum depth | Mean macro F1 across folds | Pooled macro F1 |
|---|---:|---:|---:|---:|
| Random Forest | 72 | 9 | 0.611 | 0.599 |
| XGBoost | 160 | 4 | 0.615 | 0.603 |

The folds informed feature design and selection. The scores above are validation results. We refitted the two selected models on DS1 and froze them before computing their DS2 scores. Earlier project work had already examined DS2, so the comparison describes a previously inspected test set. Independent recordings would be needed to confirm how well these changes generalise. The viewer is for coursework only.

## Reproducing this run

Run [notebook 01](../notebooks/01_data_processing.ipynb) in the [project environment](../README.md#run-locally). The comparison uses the original models from local runs of notebooks **03**, **06** and **07** with the pinned versions. Older copies of those files can give different results. Check the [model fingerprints](context_model_ids.json) against **Guide** in the viewer. To repeat the update and write fresh comparison files, run the following from the project root.

```bash
python notebooks/train_context.py
python demo/build_viewer.py --report --open
```

[Training folds and settings](results_context_cv.csv) · [Overall results](results_context_test.csv) · [Class metrics](results_context_per_class.csv) · [Confusion matrices](results_context_confusion.csv) · [Errors by recording](results_context_by_record.csv)
