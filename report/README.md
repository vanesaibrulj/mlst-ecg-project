# Project 16 report and supporting evidence

[**Read the project report (PDF)**](MLST_ECG_Report.pdf) · [Watch the demo (MP4)](../demo/MLST_ECG_Demo.mp4) · [Reproduction guide](../docs/README.md)

The report covers the MLST assignment on [page 17 of the course brief](../MLST_List_Of_Projects_2026_2027.pdf#page=17). The 20-page report includes nine code excerpts. It separates model selection from the comparison on DS2. The split experiment uses only development recordings. The final comparison uses the same 21 DS2 patients for every row.

| Pages | Topic | Evidence |
|---|---|---|
| 1-4 | Research, references, labels and signal processing | [Dataset](../data/README.md), [cohort counts](methodology_partition_counts.csv), [record assignments](proposed_patient_split.csv) |
| 5 | Random beats, purged time blocks and held-out recordings | [Input overlap](methodology_overlap_summary.csv), [fixed-model scores](methodology_split_control.csv) |
| 6-7 | Development and selection | [Forest](results_random_forest_cv.csv), [SVM](results_svm_cv.csv), [XGBoost](results_xgboost_cv.csv), [context](results_context_cv.csv), [two-stage method](../s_preserving/README.md) |
| 8-9 | Average precision and common test cohort | [Per-class AP](results_context_per_class.csv), [matched baselines](matched_baselines.csv), [first eight variants](../s_preserving/comparison.csv), [S specialist](../s_specialist/results.csv) |
| 10-11 | Mistakes by class, recording and model | [Confusion counts](../s_preserving/confusion.csv), [class metrics](../s_preserving/by_class.csv), [beat predictions](../s_preserving/beat_predictions.csv) |
| 12 | What the original forest uses | [Within-record permutations](rf_permutation.csv), [analysis script](report_checks.py) |
| 13-14 | Binary classifier, rhythm rule and threshold selection | [Decision code](../s_specialist/specialist.py), [validation folds](../s_specialist/validation.csv), [threshold search](../s_specialist/thresholds.csv), [experiments](../s_specialist/results.csv) |
| 15 | Confusion matrix and dependence on record 232 | [Predictions](../s_specialist/predictions.csv), [per-record results](../s_specialist/by_record.csv) |
| 16-17 | Three example beats and both theme palettes | [Demo guide](../demo/README.md), [theme tests](../demo/test_theme.cjs) |
| 18-20 | Limitations, reproduction and bibliography | [Reproduction steps](../docs/README.md), [specialist guide](../s_specialist/README.md) |

## Build the PDF

The [report builder](build_report.py) reads the saved CSVs, code snippets, viewer colors and original ECG samples from record 200. After running notebook 01 in the [project environment](../README.md#run-locally), run these commands from the repository root.

```bash
python -m pip install reportlab==4.4.9
python report/build_report.py
```

The build uses the macOS supplemental fonts. On another system, set `MLST_FONT_DIR` to a directory with `Arial.ttf`, `Arial Bold.ttf`, `Georgia Bold.ttf` and `Courier New Bold.ttf`. Set `MLST_REPORT_DIR` to write a review copy outside the report folder. The text describes this specific experiment. If predictions change, check the calculations and revise the narrative before publishing another edition.

## Rebuild the additional analyses

Run `python report/report_checks.py` from the project root after [notebook 01](../notebooks/01_data_processing.ipynb) with the committed models and predictions. It verifies the original forest against the saved 47,527 predictions, writes the three matched baselines and records ten shuffles per feature group with seed 42. The [original baseline table](results_baseline.csv) covers 49,661 beats including record 202. Keep that historical table separate from the matched results.

The [data and baseline notes](report_sections_vanesa.md), [forest and split notes](report_sections_lamija.md), [context analysis](context_comparison.md) and [figures](figures/) provide additional detail. The PDF is the consolidated report.
