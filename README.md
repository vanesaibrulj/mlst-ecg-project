# ECG Arrhythmia Classification

[**Read the 20-page project report**](report/MLST_ECG_Report.pdf) · [Watch the 50-second demo](demo/MLST_ECG_Demo.mp4) · [Find the source tables](report/README.md) · [Reproduce the project](docs/README.md)

MLST Project 16 studies **how well a classifier recognises heartbeats from an ECG recording it has never seen**. We compare a majority-class baseline, logistic regression, Random Forest, SVM and XGBoost on the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/).

A Random Forest with the same settings scored **0.903 macro F1** when we split individual beats randomly and **0.484** when we held out entire recordings. One record accounted for 327 of the 331 fusion beats recognised under the random split. The [Random Forest report](report/report_sections_lamija.md) explains why the split matters.

![Recall by class under both validation protocols](report/figures/rf_split_by_class.png)

## Findings on unseen patients

We compared all methods on 47,527 beats from 21 patients after excluding record 202. The [matched baselines](report/matched_baselines.csv) use the same patients as all nine model variants in the PDF. The two-stage forest keeps every original S prediction, including false alarms, while using recording context to choose among N, V and F.

| Method | Accuracy | Macro F1 | S recall | V recall |
|---|---:|---:|---:|---:|
| Always N | 88.7% | 0.235 | 0.0% | 0.0% |
| Logistic regression | 92.2% | 0.495 | 2.4% | 64.7% |
| Original Random Forest | 86.8% | 0.538 | 68.3% | 90.9% |
| Context Random Forest | 94.7% | 0.614 | 11.1% | 97.9% |
| Two-stage Random Forest | 92.8% | 0.680 | 68.3% | 93.7% |
| Random Forest + S specialist | 96.3% | 0.758 | 95.5% | 97.5% |
| Two-stage SVM | 92.5% | 0.626 | 62.8% | 95.3% |
| Two-stage XGBoost | 91.4% | 0.630 | 45.1% | 93.5% |

Among the first eight variants, the two-stage forest had the highest observed macro F1. It found 1,216 of 1,781 supraventricular beats but produced 2,328 false S calls. The context forest made the fewest total errors. See [the original eight variants](s_preserving/comparison.csv) and [per-class results](s_preserving/by_class.csv).

The [S specialist](s_specialist/README.md) adds a binary XGBoost classifier and a recording-level rhythm rule. Compared with the two-stage forest, S precision rose from **34.3% to 59.3%** and false S calls fell from 2,328 to 1,167. The gain in recall depends heavily on record 232. Across the other 20 records, S recall fell from 84.25% to 80.75%. The [per-record results](s_specialist/by_record.csv) show the trade-off. [Pages 13-15 of the report](report/MLST_ECG_Report.pdf#page=13) explain the thresholds and the role of the rhythm rule.

The project classifies previously annotated beats offline. Since earlier DS2 results motivated the follow-up models, the final comparison is exploratory. Confirming the ranking requires fresh patients. This is an educational prototype.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root on macOS or Linux, run the following commands.

```bash
python3.12 -m venv ../mlst-venv
source ../mlst-venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

The [requirements file](requirements.txt) lists the versions used for this run, including scikit-learn 1.8.0, XGBoost 3.4.1, WFDB and ipywidgets. On macOS, XGBoost needs an OpenMP runtime for the same processor architecture as Python. If the import reports a missing `libomp.dylib`, install the matching runtime with `brew install libomp` and restart the kernel.

1. Open [01_data_processing.ipynb](notebooks/01_data_processing.ipynb) in JupyterLab and run all cells. The first run downloads the recordings from PhysioNet and creates `data/raw/` and `data/processed/beats.csv`. Git ignores both directories.
2. For the Random Forest experiments, run **03** and **04**. They use the same [feature code](notebooks/random_forest_features.py) and can run independently after **01**.
3. For the [standalone ECG viewer](#ecg-explorer), follow the steps below. For the notebook version, open **09** and run all cells. Use the record, start time and duration controls near the end. Both **05** and **09** load [the saved XGBoost model](models/xgboost_ds1.json). To train it again, run **07** before **05** and **09**.
4. When working locally, skip the first cell of **06**, **07** and **08** if it imports `google.colab`. The next code cell finds the project directory. In Colab, change the Drive path in the setup cell to your copy of the project.

Open the notebooks inside `notebooks/` and select the kernel from the environment above. Training notebooks write models to `models/`. Running the analysis again updates the corresponding CSV files and figures in `report/`.

## ECG Explorer

Open `demo/ECG_Viewer.html` in a browser if you already have the generated file. It works offline. Use **System**, **Light** or **Dark** in the top right. System follows changes to the device theme. The browser remembers your choice when local storage is available. Choose a recording, play the ECG, compare Random Forest, XGBoost and SVM predictions, or select a confusion matrix cell to inspect a beat.

To build it after running notebook **01**, use the project environment and run this command from the repository root.

```bash
python demo/build_viewer.py --open
```

See the [viewer guide](demo/README.md) for a short presentation walkthrough, model versions and CSV export. The generated file embeds the test recordings and is excluded from Git.

## Updated Random Forest and XGBoost

The [model comparison](report/context_comparison.md) evaluates both versions on the same 47,527 beats. The updated models use each recording's timing and waveform patterns. Random Forest macro F1 rose from 0.538 to 0.614 and XGBoost rose from 0.516 to 0.601. **Both updates missed more S beats.** The viewer opens on the updated forest and retains the original predictions for comparison.

The original models in `models/` and the frozen copies in `s_preserving/first_stage/` come from the same runs of notebooks **03**, **06** and **07** with the pinned dependencies. With the data from notebook **01** and the original models available, these commands retrain the two updated models on DS1 and refresh the test tables and viewer.

```bash
python notebooks/train_context.py
python demo/build_viewer.py --report --open
```

## Two-stage comparison

The [two-stage experiment](s_preserving/README.md) compares SVM, Random Forest and XGBoost while preserving each original model’s decisions about supraventricular beats. The [results table](s_preserving/comparison.csv) includes recall, precision and error counts. The comparison uses the saved original model versions described in the experiment so it can reproduce the published predictions across checkouts.

The comparison opens with the S specialist selected. Choose **Performance** to compare all nine variants. Use **System**, **Light** or **Dark** in the top right. System follows changes to the device theme. The browser remembers your choice when local storage is available.

After running notebook **01**, build the comparison from the saved predictions and open `s_preserving/ECG_Comparison.html` in a browser.

```bash
python s_preserving/build_comparison.py
```

## Notebook guide

| Notebook | What it does |
|---|---|
| [01 · Data processing](notebooks/01_data_processing.ipynb) | Extracts MLII beat windows, labels, RR intervals and the original DS1/DS2 split. |
| [02 · Baselines](notebooks/02_baseline.ipynb) | Evaluates the majority class and two logistic regression models on the original DS2. |
| [03 · Random Forest](notebooks/03_random_forest.ipynb) | Selects tree depth, saves the forest and analyses mistakes on held-out DS1 records. |
| [04 · Split comparison](notebooks/04_split_comparison.ipynb) | Compares two splits at fixed depth 12 and examines fusion beats by recording. |
| [05 · XGBoost error analysis](notebooks/05_error_analysis.ipynb) | Examines errors by class, patient and waveform on DS2 excluding record 202. |
| [06 · SVM](notebooks/06_svm.ipynb) | Compares linear and RBF settings on DS1 and saves the selected SVM. |
| [07 · XGBoost](notebooks/07_xgboost.ipynb) | Compares depth, tree count and class weights on DS1 and saves the model and metadata. |
| [08 · Methodology audit](notebooks/08_methodology_audit.ipynb) | Checks patient overlap, class counts, shared signal context and a third split using time blocks. |
| [09 · ECG visualisation](notebooks/09_ecg_visualization.ipynb) | Shows all 44 recordings with reference labels and XGBoost predictions for the same 21 test records as notebook 05. Both plots stop at the last available sample. |

## Reading the results

We retained 100,630 beats from 44 recordings. The four classes are **N** (normal and related), **S** (supraventricular ectopic), **V** (ventricular ectopic) and **F** (fusion). Macro F1 weights all four classes equally. Recall is the proportion of true beats of a class that the model recognises.

- **DS1** contains 50,969 beats from 22 recordings. Notebook 03 chose depth 8 by mean macro F1 across four grouped folds. Its [confusion matrix](report/figures/rf_confusion_matrix.png) pools the predictions made when each record was held out. Notebook 04 holds depth fixed at 12 for both splits.
- **DS2** contains 49,661 beats from 22 recordings. Records 201 and 202 belong to one person. Notebook 05 excludes 202, leaving 47,527 beats from 21 patients. Notebook 02 uses the full DS2. The [report checks](report/report_checks.py) rerun its baselines without 202 and measure the original forest’s reliance on waveform and timing features. Compare models on the same patients and with the same scoring method before ranking them.

See the [data and baseline report](report/report_sections_vanesa.md), [Random Forest analysis](report/report_sections_lamija.md), [misclassified beats](report/figures/rf_misclassified_beats.png) and [fusion beat analysis](report/figures/rf_fusion_folds.png). The project uses reference annotations and the interval to the next beat, so it evaluates offline classification for coursework.
