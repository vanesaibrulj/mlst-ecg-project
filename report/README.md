# Project 16 report and supporting evidence

[**Read the project report (PDF)**](MLST_ECG_Report.pdf) · [Watch the demo (MP4)](../demo/MLST_ECG_Demo.mp4) · [Reproduction guide](../docs/README.md)

The report covers the MLST assignment on [page 17 of the course brief](../MLST_List_Of_Projects_2026_2027.pdf#page=17). The results below use two distinct evaluation procedures. The split experiment uses only development recordings. The final comparison uses the same 21 DS2 patients for every row.

| Pages | Topic | Evidence |
|---|---|---|
| 1-4 | Research, references, labels and signal processing | [Dataset](../data/README.md), [cohort counts](methodology_partition_counts.csv), [record assignments](proposed_patient_split.csv) |
| 5 | Random beats, purged time blocks and held-out recordings | [Input overlap](methodology_overlap_summary.csv), [fixed-model scores](methodology_split_control.csv) |
| 6-7 | Development and selection | [Forest](results_random_forest_cv.csv), [SVM](results_svm_cv.csv), [XGBoost](results_xgboost_cv.csv), [context](results_context_cv.csv), [two-stage method](../s_preserving/README.md) |
| 8-9 | Average precision and common test cohort | [Per-class AP](results_context_per_class.csv), [matched baselines](matched_baselines.csv), [all model versions](../s_preserving/comparison.csv) |
| 10-11 | Mistakes by class, recording and model | [Confusion counts](../s_preserving/confusion.csv), [class metrics](../s_preserving/by_class.csv), [beat predictions](../s_preserving/beat_predictions.csv) |
| 12 | What the original forest uses | [Within-record permutations](rf_permutation.csv), [analysis script](report_checks.py) |
| 13-16 | Viewer, limitations, reproduction and bibliography | [Demo guide](../demo/README.md), [reproduction steps](../docs/README.md) |

## Rebuild the additional analyses

Run `python report/report_checks.py` from the project root after [notebook 01](../notebooks/01_data_processing.ipynb) with the committed models and predictions. It verifies the original forest against the saved 47,527 predictions, writes the three matched baselines and records ten shuffles per feature group with seed 42. The [original baseline table](results_baseline.csv) covers 49,661 beats including record 202. Keep that historical table separate from the matched results.

The [data and baseline notes](report_sections_vanesa.md), [forest and split notes](report_sections_lamija.md), [context analysis](context_comparison.md) and [figures](figures/) provide additional detail. The PDF is the consolidated report.
