[![MLST 16 · ECG Arrhythmia Classification · MIT-BIH record 200](demo/pulse-cover.svg)](https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/?theme=dark)

<p align="center">
<a href="https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/?theme=dark"><img src="demo/pulse-lab.svg" width="180" alt="Open ECG Lab"></a>
<a href="https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/analyze.html"><img src="demo/pulse-upload.svg" width="195" alt="Analyze New ECG"></a>
<a href="https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/pulse.html"><img src="demo/pulse-slides.svg" width="110" alt="Pulse presentation"></a>
<a href="report/MLST_Documentation.pdf"><img src="demo/pulse-study.svg" width="113" alt="Read the report"></a>
<a href="report/MLST_Lab_Tour.mp4?raw=true"><img src="demo/pulse-tour.svg" width="159" alt="Watch demo · 54 seconds"></a>
</p>

<p align="center">
<strong>University of Sarajevo · Faculty of Electrical Engineering · DSAI</strong><br>
MLST · Topic 16 · Vanesa Ibrulj · Lamija Imširović · Tajra Halilović
</p>

[Research questions](#research-questions) · [54-second tour](report/MLST_Lab_Tour.mp4?raw=true) · [Implementation](#from-signal-to-code) · [Run locally](#run-locally) · [Notebooks](#notebook-guide) · [Team](#team)

## One forest, three scores

**Can a model recognise an unusual heartbeat in a patient it has never seen?** We kept the Random Forest settings fixed and changed which beats it could see during training. Its macro F1 dropped from **0.903 to 0.484** when we held out entire recordings.

![DS1 macro F1 for random beats, purged windows and whole recordings](demo/pulse-split.svg)

Removing overlapping windows explains only part of the gap. Even with separate windows, the same person's rhythm and waveform can appear on both sides of a random split. A single recording supplied **327 of the 331** correctly identified fusion beats in the random experiment.

[Split experiment](notebooks/04_split_comparison.ipynb) · [Overlap audit](notebooks/08_methodology_audit.ipynb) · [Recall by class](report/figures/rf_split_by_class.png) · [Forest analysis](report/report_sections_lamija.md)

## Research questions

![Split, beat, models, errors and upload](demo/pulse-map.svg)

| Question | What we found | Evidence |
| --- | --- | --- |
| [01 · Does the split matter?](#one-forest-three-scores) | Macro F1 stayed at 0.842 after removing overlap but fell to 0.484 on held-out records. | [Audit](notebooks/08_methodology_audit.ipynb) |
| [02 · Can we trace one decision?](#follow-one-heartbeat) | Beat 52 in record 200 went from N to V in the second SVM stage. | [Lab](https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/?theme=dark) |
| [03 · Which model led?](#findings-on-unseen-patients) | The S specialist led on 21 records. The context forest led without record 232. | [By record](s_specialist/by_record.csv) |
| [04 · Which beats did we miss?](#which-beats-did-the-specialist-miss) | The specialist labelled 213 fusion beats as N. | [Predictions](s_specialist/predictions.csv) |
| [05 · Can we start with voltage alone?](#analyze-new-ecg) | A separate browser model classified 85 beats in the sample minute. | [Sample CSV](demo/sample.csv?raw=true) |

We retained **100,630 beats from 44 recordings** in the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). The lab groups beats into **N** (normal and related), **S** (supraventricular ectopic), **V** (ventricular ectopic) and **F** (fusion). A model that always predicts N gets 88.7% accuracy on the matched test set while missing every S, V and F beat. Macro F1 gives each class equal weight.

## Follow one heartbeat

[**Open Pulse in your browser**](https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/pulse.html) · [Open the dark ECG lab](https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/?theme=dark) · [Meet the team](#team)

Pulse has eight chapters. Use **Next**, the right arrow or a presentation remote to reveal each explanation and advance. Choose **Results** to see the patient sensitivity check or **Product** to open the lab.

The trace shows voltage over time on the modified lead II channel (MLII). A reference annotation tells us where to centre the window. The model receives waveform and timing features. We keep the reference class for scoring.

| Record 200 | Reference | First decision | Second decision | What changed |
| --- | --- | --- | --- | --- |
| Beat 52 | V | SVM · N | Two-stage SVM · V | Recovered a ventricular beat |
| Beat 444 | N | Two-stage RF · S | Specialist · N | Removed a false alarm |
| Beat 295 | S | Two-stage RF · S | Specialist · N | Missed a real S beat |

<details>
<summary><b>Reproduce the three decisions from the repository root</b></summary>

```python
from demo.audit import read_predictions

beats = read_predictions()
cases = beats.loc[beats.record.eq("200")].set_index("beat")
print(cases.loc[[52, 444, 295], ["reference", "svm", "svm_keep", "rf_keep", "rf_specialist"]])
```

The [audit](demo/audit.py) checks that record, beat number and reference agree before joining the two prediction files. This prevents a shifted row from making a correct prediction look wrong.

</details>


[![ECG Comparison showing beat 52 in record 200 and all nine predictions](demo/preview.jpg)](https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site)

Choose **Presentation mode** for a six-step tour with arrow keys or automatic playback. For a hands-on comparison, try these steps.

1. Start on **record 200, beat 52**. The reference is V. Original SVM predicts N. Select the two-stage SVM prediction to see where the models disagree.
2. Choose **Next error** or press **E**. Compare the waveform, reference label and both RR intervals.
3. Select **Random Forest · S specialist**, then **Performance → Without 232**. Compare S recall and precision with **All 21 records**. Select a non-zero confusion matrix cell to inspect an example. Export CSV uses the current evaluation set in Performance.

The public lab loads about 19 MB of signal and prediction data on first use. The browser displays saved decisions. It runs no model training and requires no account. The [offline version](#two-stage-comparison) works without a network connection once built.

<details>
<summary><b>How do SVM and XGBoost settings affect validation?</b></summary>

Both searches hold out entire DS1 recordings. The linked charts show mean macro F1 across four folds. Variation across folds matters when the leading scores are close.

| [SVM](notebooks/06_svm.ipynb) | [XGBoost](notebooks/07_xgboost.ipynb) |
| --- | --- |
| [SVM grouped validation](report/figures/svm_cv_comparison.png) | [XGBoost grouped validation](report/figures/xgboost_cv_comparison.png) |
| RBF · C = 10 · balanced weights | 150 trees · depth 3 · inverse-frequency weights |

</details>

## Findings on unseen patients

![Original and two-stage models on the same patients](demo/pulse-models.svg)

The largest change came from Random Forest. Its macro F1 rose by **0.142** while S recall stayed at 68.3%. The second stage preserves the first model’s S calls, so any change in its predictions comes from the other three classes.


We compared all methods on 47,527 beats from 21 patients after excluding record 202. The [matched baselines](report/matched_baselines.csv) use the same patients as all nine model variants in the PDF. The two-stage forest keeps every original S prediction, including false alarms, while using recording context to choose among N, V and F.

| Method | Accuracy | Macro F1 | S recall | V recall |
|---|---:|---:|---:|---:|
| Always N | 88.7% | 0.235 | 0.0% | 0.0% |
| Logistic regression | 92.2% | 0.495 | 2.4% | 64.7% |
| Logistic regression, balanced | 67.6% | 0.397 | 25.9% | 67.4% |
| Original SVM | 78.1% | 0.492 | 62.8% | 89.8% |
| Two-stage SVM | 92.5% | 0.626 | 62.8% | 95.2% |
| Original XGBoost | 81.6% | 0.516 | 45.1% | 89.9% |
| Context XGBoost | 93.8% | 0.601 | 14.1% | 97.5% |
| Two-stage XGBoost | 91.4% | 0.630 | 45.1% | 93.5% |
| Original Random Forest | 86.8% | 0.538 | 68.3% | 90.9% |
| Context Random Forest | 94.7% | 0.614 | 11.1% | 97.9% |
| Two-stage Random Forest | 92.8% | 0.680 | 68.3% | 93.7% |
| **Random Forest + S specialist** | **96.3%** | **0.758** | **95.5%** | 97.5% |

Among the first eight variants, the two-stage forest had the highest observed macro F1. It found 1,216 of 1,781 supraventricular beats but produced 2,328 false S calls. The context forest made the fewest total errors among those eight. See [the original eight variants](s_preserving/comparison.csv) and [per-class results](s_preserving/by_class.csv).

The [S specialist](s_specialist/README.md) adds a binary XGBoost classifier and a recording-level rhythm rule. Compared with the two-stage forest, S precision rose from **34.3% to 59.3%** and false S calls fell from 2,328 to 1,167. The gain in recall depends heavily on record 232. Across the other 20 records, S recall fell from 84.25% to 80.75%. The [per-record results](s_specialist/by_record.csv) show the trade-off. [Pages 13-15 of the report](report/MLST_Documentation.pdf#page=13) explain the thresholds and the role of the rhythm rule.

The project classifies previously annotated beats offline. Since earlier DS2 results motivated the follow-up models, the final comparison is exploratory. Confirming the ranking requires fresh patients. This is an educational prototype.

## Which beats did the specialist miss?

![Confusion matrix for the S specialist](demo/pulse-errors.svg)

Each row contains one reference class. Follow a row across to see how the model labelled those beats. **Bold counts** mark correct classifications.

| Reference ↓ / Prediction → | N | S | V | F | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| N · Normal and related | **40,839** | 1,118 | 174 | 28 | 96.9% |
| S · Supraventricular | 54 | **1,701** | 26 | 0 | 95.5% |
| V · Ventricular | 22 | 48 | **3,120** | 10 | 97.5% |
| F · Fusion | 213 | 1 | 75 | **98** | 25.3% |

The specialist caught 1,701 of 1,781 S beats. Of the 2,868 calls it marked S, only 1,701 were correct. That explains how **95.5% recall** can coexist with **59.3% precision**. Fusion remains the largest weakness by recall.

```python
import pandas as pd

data = pd.read_csv("s_specialist/predictions.csv", dtype={"record": str})
labels = list("NSVF")
counts = pd.crosstab(data.reference, data.rf_specialist).loc[labels, labels]
print(counts)
print(counts.div(counts.sum(axis=1), axis=0).round(3))
```

### What changes without record 232?

![Macro F1 with and without record 232](demo/pulse-cohort.svg)

Record 232 supplies **1,381 of the 1,781 S beats** in the matched test set. Removing it changes which model leads on macro F1.

| Evaluation set | S hits, two-stage RF | S hits, specialist | Specialist S precision | Highest macro F1 |
|---|---:|---:|---:|---|
| 21 records · 47,527 beats | 1,216 / 1,781 | 1,701 / 1,781 | 59.3% | Specialist · 0.758 |
| 20 records · 45,749 beats | 337 / 400 | 323 / 400 | 22.3% | Context RF · 0.677 |

On the remaining 20 records the specialist still improves macro F1 over the two-stage forest (0.663 vs 0.623), despite detecting 14 fewer S beats. Comparing just those two methods tells a different story from ranking all nine.

The [audit](demo/audit.py) draws 21 recordings with replacement 5,000 times (seed 42). Each pair of models sees the same draw. We sum the confusion matrices before calculating each score, so longer recordings contribute more beats. The central 95% of **specialist minus two-stage RF** differences spans **+0.012 to +0.119 macro F1** and **−18.2 to +34.6 percentage points of S recall**. The latter range includes declines and improvements. These exploratory intervals describe sampling variation across this small cohort. They cannot account for model choices informed by previous test results.

## Analyze New ECG

[**Open local analysis ↗**](https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/analyze.html) · [Download the sample](demo/sample.csv?raw=true) · [Detector and classifier](demo/detect.js) · [Training and evaluation](demo/train_upload.py)

[![Voltage from record 200 and predicted counts for the first minute](demo/pulse-sample.svg)](https://mlst-ecg-explorer.denis-halilo-0618.chatgpt.site/analyze.html)

Load the first minute of MIT-BIH record 200. The input contains **21,600 voltage samples and no labels**. The detector finds 87 peaks. The forest classifies 85 interior beats as 51 N, 2 S, 32 V and 0 F. These are predictions. Use **Next flagged beat** to inspect individual calls and **Export predictions** to save the table.

| Comparison lab | Analyze New ECG |
| --- | --- |
| Uses annotated peak locations | Estimates locations from the waveform |
| Reads nine saved prediction columns | Runs a separate 48-tree forest in the browser |
| Compares predictions with human labels | Accepts an unlabelled recording and shows predictions only |

Choose a one-column MLII CSV in millivolts at 360 Hz or select both files of a two-channel MIT-BIH format 212 recording (.hea and .dat). Use 10 seconds to 33 minutes. The browser cannot verify the lead or rate of a CSV. The analysis runs locally. Use de-identified research data only.

### How well does automatic detection work?

The lab starts with known peak locations. Here a missed peak can also cost us a classification, so the two macro F1 scores measure different tasks.

We matched 47,390 of 47,576 annotated peaks within 150 ms. The detector produced 99 unmatched peaks. The complete pipeline scored **0.419 macro F1** with missed and unmatched beats included. It identified only 3 of 387 fusion beats and 321 of 1,782 S beats. An unflagged trace cannot rule out an abnormality. See pages 30 and 31 for the evaluation protocol.

<details><summary><b>Run the upload tests or rebuild the standalone analyzer</b></summary>

From the repository root with Node 18+ and the project Python environment installed, run these commands.

```bash
node demo/test_upload.cjs
python demo/build_upload.py ../ecg-web
```

Open `../ecg-web/analyze.html` locally. To repeat training in a separate checkout, run `python demo/train_upload.py data/raw` with the 43 required MIT-BIH records. This regenerates the browser forest and sample. Run `node demo/test_upload.cjs data/raw` to check the reference sample against the binary recording. The fixed prediction counts test the shipped model and can change after retraining with different library versions.

</details>

## From signal to code

| Feature | Construction | Reason |
| --- | --- | --- |
| 39 waveform values | Centre 234 samples and average blocks of six | Preserve beat shape at lower resolution |
| 2 RR intervals | Measure time from the previous peak and to the next | Capture local rhythm |
| 2 relative intervals | Divide by the recent mean interval | Compare timing across different resting rates |

[Feature implementation](notebooks/random_forest_features.py) · [Inspect the split audit](notebooks/08_methodology_audit.ipynb)

| How much signal overlaps? | How does the score change? |
| --- | --- |
| [Overlapping DS1 windows](report/figures/methodology_overlap.png) | [Three DS1 split protocols](report/figures/methodology_split_control.png) |

Removing overlapping windows still leaves a macro F1 of 0.842 when the same patients appear in training and validation. The grouped score of 0.484 shows why patient identity matters even after the purge.

## Verify the implementation

Run these checks from the repository root after installing the dependencies below. The audit reads the two saved prediction files without downloading waveforms or retraining models.

```bash
python demo/test_audit.py
python demo/audit.py
node demo/test_theme.cjs
```

- [Prediction checks](demo/audit.py) require matching row keys, complete beat sequences, the expected test records, valid class labels and unchanged S decisions in all three two-stage models.
- [Signal preparation](demo/build_viewer.py) keeps Q events until both RR intervals are computed. The web build checks reference labels and counts against the MLII annotations. The offline build also checks waveform samples and timing against the processed CSV.
- [Shared browser code](demo/signal.js) decodes the signal and computes metrics for the selected records. Macro F1 averages N, S, V and F with zero for an absent class with no predictions. Recall is undefined for a class with no reference beats.
- After notebook 01, build the [public viewer](demo/build_web.py) in a fresh folder with `python demo/build_web.py --out ../ecg-web`. Serve that folder with `python -m http.server 8000 --bind 127.0.0.1 --directory ../ecg-web` and visit [localhost](http://127.0.0.1:8000). The two pages share one signal file.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root on macOS or Linux, run the following commands.

```bash
python3.12 -m venv ../mlst-venv
source ../mlst-venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

On Windows PowerShell, use the virtual environment directly.

```powershell
py -3.12 -m venv ..\mlst-venv
..\mlst-venv\Scripts\python.exe -m pip install -r requirements.txt
..\mlst-venv\Scripts\python.exe -m jupyterlab
```

The [requirements file](requirements.txt) lists the versions used for this run, including scikit-learn 1.8.0, XGBoost 3.4.1, WFDB and ipywidgets. On macOS, XGBoost needs an OpenMP runtime for the same processor architecture as Python. If the import reports a missing `libomp.dylib`, install the matching runtime with `brew install libomp` and restart the kernel.

1. Open [01_data_processing.ipynb](notebooks/01_data_processing.ipynb) in JupyterLab and run all cells. The first run downloads the recordings from PhysioNet and creates `data/raw/` and `data/processed/beats.csv`. Git ignores both directories.
2. For the Random Forest experiments, run **03** and **04**. They use the same [feature code](notebooks/random_forest_features.py) and can run independently after **01**.
3. For the [standalone ECG viewer](#ecg-explorer), follow the steps below. For the notebook version, open **09** and run all cells. Use the record, start time and duration controls near the end. Both **05** and **09** load [the saved XGBoost model](models/xgboost_ds1.json). To train it again, run **07** before **05** and **09**.
4. Run **06**, **07** and **08** from the first cell. Their Drive setup only runs in Colab. In Colab, change the Drive path in the setup cell to your copy of the project.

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

## Team

**ETF Sarajevo · Data Science and Artificial Intelligence · MLST 16**

| Contributor | Project work | Start here |
| --- | --- | --- |
| **Vanesa Ibrulj** | MIT-BIH acquisition, beat extraction, class mapping and baselines | [Data processing](notebooks/01_data_processing.ipynb) · [Baseline](notebooks/02_baseline.ipynb) |
| **Lamija Imširović** | Random Forest, split comparison and initial error analysis | [Forest](notebooks/03_random_forest.ipynb) · [Split experiment](notebooks/04_split_comparison.ipynb) |
| **Tajra Halilović** | SVM, XGBoost and methodology audit | [SVM](notebooks/06_svm.ipynb) · [Boosting](notebooks/07_xgboost.ipynb) · [Audit](notebooks/08_methodology_audit.ipynb) |

## Data credit

The banner shows reference annotations over a three-second segment of record 200. The online viewers use the same source recordings. Moody, G. B. & Mark, R. G. (2005). [MIT-BIH Arrhythmia Database, version 1.0.0](https://doi.org/10.13026/C2F305). PhysioNet · [ODC Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).
