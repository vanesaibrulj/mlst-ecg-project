# ECG Explorer

[Watch the 50-second demo](MLST_ECG_Demo.mp4) · [Read the project report](../report/MLST_ECG_Report.pdf#page=16) · [Build both viewers](../docs/README.md)

The captioned video uses the original waveforms and saved predictions for beats 52, 295 and 444 in record 200. To inspect them interactively, open **Find beat** in [ECG Comparison](../s_preserving/README.md).

Open **`ECG_Viewer.html`** in a browser. The file contains the ECG traces and predictions from the original Random Forest, XGBoost and SVM plus two updated tree models and the [S specialist](../s_specialist/README.md). Use **System**, **Light** or **Dark** in the top right. System follows changes to the device theme. The browser remembers your choice when local storage is available. It works offline without Python, a server or Jupyter. The HTML embeds recordings, so Git ignores it. To create it from a fresh checkout, follow the build steps below.

## Try it in a presentation

1. The viewer opens on **Record 200, beat 444 at 05:07.061**. The reference class is N. Both original tree models predict S, both updated models predict N and SVM predicts N. Select a model in the table to see its predictions on the waveform.
2. Choose **Both labels**. The upper row shows the selected prediction and the lower row shows the reference. A pink dot marks a mismatch between the selected prediction and the reference. **Next error** or **E** jumps to the next mistake for the selected model.
3. Choose **Find beat** or click the beat number in **Beat inspector** to enter a beat number or open an example from record 200. Click another beat or press **←** and **→** to inspect its waveform and adjacent RR intervals. Use **Play** to move the trace, drag the overview to seek and choose a 5, 10 or 20 second window.
4. In **Performance**, compare all six versions across all 21 records or just the current record. Select any nonzero confusion matrix cell to jump to an example. Rows give the reference class and columns give the prediction.
5. **Export CSV** saves every beat in the current recording, or in the selected evaluation set on the Performance tab. Each row contains a one-based beat number, zero-based sample index, timestamp, adjacent RR intervals in milliseconds, reference class and six predictions. The last three columns contain the two context models and `rf_s_specialist`.

## Build from the project

Use the [project environment](../README.md#run-locally) and run [notebook 01](../notebooks/01_data_processing.ipynb) to create `data/raw/` and `data/processed/beats.csv`. From the repository root, run

```bash
python demo/build_viewer.py --open
```

Omit `--open` to create the file without launching a browser. To use a separate set of trained models, pass `--models-dir /path/to/models`. Both forests must match the [saved specialist fingerprints](../s_specialist/model_ids.json). If they change, regenerate the matching two-stage predictions and [specialist results](../s_specialist/README.md#reproduce) before rebuilding.

The [comparison report](../report/context_comparison.md) describes the gains and the drop in S recall. To retrain only the updated classifiers, run `python notebooks/train_context.py` from the repository root. This creates `context_rf_ds1.joblib`, `context_xgb_ds1.json` and `context_ds1_metadata.json` in `models/`. Use `python demo/build_viewer.py --report` to rebuild the viewer and the comparison tables.

For the original models, the builder reads `random_forest_ds1.joblib`, `svm_ds1.joblib`, `xgboost_ds1.json` and `xgboost_ds1_metadata.json`. Only use trusted model files. To reproduce a run with the versions pinned in this project, use the models saved by notebooks **03**, **06** and **07** in that environment. If scikit-learn warns about a model saved with a different version, retrain that model with the matching notebook before using the results. Under **Guide**, compare the model file fingerprints to check that two viewers use the same trained models.

## What the viewer measures

The ECG leads come from the [MIT-BIH Arrhythmia Database on PhysioNet](https://physionet.org/content/mitdb/1.0.0/). The viewer uses MLII at 360 Hz and 47,527 annotated beats from DS2. It excludes record 202 because record 201 belongs to the same person and is in the training set. Each beat has a 234-sample window. The builder checks its label, samples and adjacent RR intervals against the processed CSV before embedding the recording.

The classes are **N** (normal and related), **S** (supraventricular ectopic), **V** (ventricular ectopic) and **F** (fusion). Macro F1 averages all four classes. A class with neither reference beats nor predictions contributes zero. The viewer shows a dash for undefined precision, recall or specificity. The scores describe this fixed test set. The grouped cross-validation results from notebook 03 use different records.

The original models use [43 features](../notebooks/random_forest_features.py). The updated models use [46 timing and shape features](../notebooks/ecg_context.py) computed within each recording. The specialist combines the forests, a 54-feature binary classifier and a rhythm rule. All versions require information from subsequent beats. Playback shows precomputed classifications for teaching. The viewer cannot classify live ECGs or provide a diagnosis.

## Tests

Run the following commands from the repository root after building both viewers. The tests check signal encoding, beat alignment, window bounds, validation folds and model fingerprints. They also compare the predictions for each beat across both viewers.

```bash
python -m unittest discover -s demo
python -m unittest discover -s notebooks
python -m unittest discover -s s_preserving
python -m unittest discover -s s_specialist
```

For an optional theme check, run `node demo/test_theme.cjs`. It simulates changes to the system theme, manual overrides, redraws and blocked storage in both viewers.
