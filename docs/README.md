# Reproducing the ECG project

[Project report](../report/MLST_ECG_Report.pdf) · [50-second demo](../demo/MLST_ECG_Demo.mp4) · [Evidence index](../report/README.md)

## Run the viewers with saved models

1. Set up [Python 3.12 and the pinned dependencies](../README.md#run-locally).
2. Run [notebook 01](../notebooks/01_data_processing.ipynb) once. Verify that `data/processed/beats.csv` contains 100,630 data rows.
3. From the repository root with the environment active, run the following commands.

```bash
python demo/build_viewer.py
python s_preserving/build_comparison.py
```

Open `demo/ECG_Viewer.html` or `s_preserving/ECG_Comparison.html` in a browser. Both cover 47,527 beats from 21 test patients. The [Explorer walkthrough](../demo/README.md) covers model selection and export. The [comparison guide](../s_preserving/README.md) describes the three example beats and all nine prediction columns. The [specialist guide](../s_specialist/README.md) explains when the binary classifier and rhythm rule change S decisions. Both viewers offer System, Light and Dark themes.

## Reproduce the experiments

Follow the [notebook order](../notebooks/README.md) for baseline training, original models, split controls and error analysis. Training replaces local outputs. The two-stage run uses frozen copies of the original models in `s_preserving/first_stage/`. Check fingerprints if you train a different version.

```bash
python notebooks/train_context.py
python s_preserving/train_preserving.py
python s_preserving/evaluate.py
python s_specialist/train.py
python s_specialist/evaluate_s.py
python demo/build_viewer.py --report
python s_preserving/build_comparison.py
python report/report_checks.py
```

## Verify the outputs

```bash
python -m unittest discover -s demo
python -m unittest discover -s notebooks
python -m unittest discover -s s_preserving
python -m unittest discover -s s_specialist
```

For an optional check of theme switching, run `node demo/test_theme.cjs`. To rebuild the PDF, follow the [report instructions](../report/README.md#build-the-pdf).

Check the [comparison table](../s_preserving/comparison.csv) for 3,404 errors in the two-stage forest. Verify that S counts match the original forest at 1,216 correct and 2,328 false positives. For the [S specialist](../s_specialist/results.csv), expect 1,769 errors, 1,701 correct S calls, 1,167 false S alerts and 80 misses. The [additional analysis](../report/report_checks.py) checks saved forest labels before running the permutation experiment.
