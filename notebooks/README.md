# Notebook guide

Use the [project environment](../README.md#run-locally). Select its Jupyter kernel and run [01](01_data_processing.ipynb) first. On local machines skip the Colab-only setup cells in 06, 07 and 08. The [full reproduction guide](../docs/README.md) also covers the context models, GUI builds and tests.

| Order | Notebook | Purpose |
|---|---|---|
| 1 | [01 Data processing](01_data_processing.ipynb) | Download MIT-BIH and create the ordered beat table. |
| 2 | [02 Baseline](02_baseline.ipynb) | Evaluate the majority class and two logistic models on published DS2. |
| 3 | [03 Random Forest](03_random_forest.ipynb) | Select depth on grouped DS1 folds and fit the forest. |
| 4 | [04 Split comparison](04_split_comparison.ipynb) | Compare random beats against held-out records at fixed depth. |
| 5 | [06 SVM](06_svm.ipynb) | Tune the scaled linear and radial classifiers. |
| 6 | [07 XGBoost](07_xgboost.ipynb) | Compare weighted tree settings and save the classifier and metadata. |
| 7 | [05 Error analysis](05_error_analysis.ipynb) | Inspect per-record and per-class errors with saved models. |
| 8 | [08 Methodology audit](08_methodology_audit.ipynb) | Check patient overlap, feature spans and purged blocks. |
| 9 | [09 ECG visualization](09_ecg_visualization.ipynb) | Explore records with an interactive trace and XGBoost predictions. |

[Report page 9](../report/MLST_ECG_Report.pdf#page=9) uses [matched baselines](../report/matched_baselines.csv) excluding 202. The script [report_checks.py](../report/report_checks.py) reproduces these separately from notebook 02.
