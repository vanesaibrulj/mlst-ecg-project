# ECG Arrhythmia Classification

MLST Project 16 uses machine learning to classify individual heartbeats in electrocardiogram (ECG) recordings. The goal is to flag unusual beats so a reviewer can find them more easily in a long recording.

## Data and approach

We use the MLII lead from the MIT-BIH Arrhythmia Database. Each example is a short signal window around one annotated heartbeat, along with the time to the previous and next beats. The four classes are N (normal and related beats), S (supraventricular ectopic beats), V (ventricular ectopic beats) and F (fusion beats). [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)

We compare logistic regression and Random Forest with a baseline that predicts the most common class. Since N beats are much more common, we measure macro F1 across all four classes and report how many true S beats the model identifies.

## Research question

**How much harder is it to classify beats from an ECG record the model has never seen?** Beats from the same recording can look alike. Randomly splitting individual beats puts some of those familiar patterns in both training and validation.

In the DS1 experiment, the same Random Forest settings gave a macro F1 of **0.901** with a random beat split and **0.484** when whole records were held out. [Split experiment](notebooks/04_split_comparison.ipynb) · [Comparison figure](report/figures/split_comparison_random_forest.png)

## Run the project

Install the dependencies in the environment used by your notebook kernel.

```bash
python -m pip install wfdb numpy pandas matplotlib scikit-learn==1.8.0 joblib ipykernel
```

Run [data preparation](notebooks/01_data_processing.ipynb) from `notebooks/` to generate `data/processed/beats.csv`. Then open the [baseline](notebooks/02_baseline.ipynb), [Random Forest](notebooks/03_random_forest.ipynb) or [split comparison](notebooks/04_split_comparison.ipynb) notebook.
