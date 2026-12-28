# Can we improve ECG classification while keeping S detection unchanged?

**Yes, compared with the three original models.** Each two-stage classifier improved both accuracy and macro F1 on these 47,527 beats. Each kept precisely the same S predictions as its own original model. This preserves S recall and precision, including the original mistakes.

## View the comparison offline

Open `ECG_Comparison.html` in a browser. It opens on the waveform for record 200, beat 52, with **Random Forest · S specialist** selected. It includes the eight models below and the [S specialist](../s_specialist/README.md), which can revise S decisions. Use **System**, **Light** or **Dark** in the top right. System follows changes to the device theme. The browser remembers your choice when local storage is available. Select any model in **Performance** to change the summary and confusion matrix. Click a matrix cell to inspect a matching beat on the waveform. Open **Find beat** to jump to a numbered beat in the current record or choose any of the three examples below. A pink marker shows where the active model disagrees with the reference annotation. **Export CSV** saves predictions for the displayed scope.

The comparison runs from saved outputs and needs no server or Python installation once built. The generated file contains ECG recordings and is excluded from Git. To build it from the saved predictions after preparing the data with notebook 01, run `python s_preserving/build_comparison.py` from the project folder. This checks the beat order and S decisions and matches each waveform and RR interval against the processed data. The original demo remains separate.

The specialist raised overall S precision from 34.3% to 59.3% and S recall from 68.3% to 95.5% compared with the two-stage forest. Excluding record 232, S recall dropped from 84.25% to 80.75%. The viewer shows both comparisons. See [all specialist results](../s_specialist/results.csv) for the role of the rhythm rule.

## How the original eight models compare

The original models use 43 features. The previous update uses recording context to classify all four classes. The two-stage experiment reserves the S decision for the original model and uses recording context to distinguish N, V and F.

| Model | Version | Accuracy | Macro F1 | S recall | S precision | V recall | F recall |
|---|---|---:|---:|---:|---:|---:|---:|
| SVM | Original | 78.1% | 0.492 | 62.8% | 33.7% | 89.8% | 5.7% |
| SVM | **Two-stage** | **92.5%** | **0.626** | **62.8%** | 33.7% | 95.3% | 13.7% |
| Random Forest | Original | 86.8% | 0.538 | 68.3% | 34.3% | 90.9% | 11.1% |
| Random Forest | Previous update | 94.7% | 0.614 | 11.1% | 34.7% | 97.9% | 25.3% |
| Random Forest | **Two-stage** | **92.8%** | **0.680** | **68.3%** | 34.3% | 93.7% | 25.3% |
| XGBoost | Original | 81.6% | 0.516 | 45.1% | 24.7% | 89.9% | 74.9% |
| XGBoost | Previous update | 93.8% | 0.601 | 14.1% | 26.3% | 97.5% | 30.5% |
| XGBoost | **Two-stage** | **91.4%** | **0.630** | **45.1%** | 24.7% | 93.5% | 30.2% |

**Two-stage Random Forest** had the highest macro F1 and retained 1,216 correct S predictions from 1,781 S beats. Its original S decisions also impose a ceiling. They include 2,328 false positives and 565 misses. Even perfect predictions on all other beats would cap accuracy at 93.9% with those exact S decisions. Preserving recall alone would allow correcting false alarms, so this ceiling only applies to the strict rule tested here.

**Two-stage SVM** corrected 7,037 earlier mistakes and introduced 232 new ones. It made fewer errors on 17 of 21 recordings. There was a trade-off for fusion beats. Two-stage XGBoost recognised only 117 of 387 F beats, compared with 290 for the original model.

## Three examples from recording 200

| Beat | Reference | What happened |
|---|---|---|
| 52 | V | The original SVM predicted N. The two-stage SVM predicted V. |
| 295 | S | The previous tree update missed this beat. Both two-stage tree models kept the correct original S call. The specialist predicted N. |
| 444 | N | Both original tree models called it S. The previous update fixed that error, but preserving every S decision brings the false alarm back. Both SVM versions and the specialist classified it correctly. |

## Training and validation

[Notebook 06](../notebooks/06_svm.ipynb) trained the original balanced RBF SVM with C = 10. The earlier recording-context update changed only the tree models. For this experiment, the first stage uses each original classifier's predicted label. If the prediction is S, it stands. Otherwise the model chooses N, V or F.

- For SVM, the second stage is a newly trained RBF SVM using the 46 [recording-context features](../notebooks/ecg_context.py). The feature extractor processes complete recordings without labels before selecting the N, V and F training rows. A scaler is fitted within each training fold. Four candidates combined C = 1 or 10 with inverse-frequency exponents 0.5 or 1. The best mean grouped macro F1 used C = 10 and exponent 0.5.
- For Random Forest and XGBoost, the second stage uses the highest N, V or F score from the corresponding previous update. Neither model consults reference labels at inference.

We reran both stages on four DS1 folds with whole recordings held out. Mean macro F1 rose from 0.430 to 0.532 for SVM, 0.499 to 0.552 for Random Forest and 0.497 to 0.547 for XGBoost. The previous context models scored higher on those folds (0.611 for Random Forest and 0.615 for XGBoost). These are development scores. The SVM settings were selected on those folds. The selected specialist was refitted on 50,026 non-S training beats.

The table above uses 21 DS2 recordings with record 202 excluded because the same person contributed record 201 to DS1. The earlier evaluation on DS2 motivated this follow-up. These comparisons are exploratory and need fresh patients for independent confirmation. All models use offline annotated beats and are for coursework only.

## Reproduce the experiment

The [first_stage](first_stage) folder freezes the original classifiers for this experiment. The default Explorer uses matching copies in [models](../models). Both viewers share the two context models. The comparison also uses its own second-stage SVM. The tests compare the saved model fingerprints and check every shared prediction when both viewers have been built.

With the data and [project environment](../README.md#run-locally) ready, run the following commands from the MLST-ECG folder. Skip the first command to use the saved second-stage SVM.

```bash
python s_preserving/train_preserving.py
python s_preserving/evaluate.py
python s_preserving/build_comparison.py
python -m unittest discover -s s_preserving
```

These commands replace the saved results in this folder. If the forests have changed, regenerate the [specialist predictions](../s_specialist/README.md#reproduce) before building the viewer. The figures above describe the model files listed in `model_ids.json` at the time of the experiment. Re-evaluating with other versions of the original model files can change the predictions. The saved `svm_nvf_ds1.joblib` is the second stage and needs the original SVM for four-class predictions. In the [beat-level export](beat_predictions.csv), columns ending in `_keep` give two-stage predictions and `_context` denotes the previous tree update.

[Overall results](comparison.csv) · [Class metrics](by_class.csv) · [Confusion matrices](confusion.csv) · [Per-record results](by_record.csv) · [Grouped validation](grouped_validation.csv) · [Model fingerprints](model_ids.json)
