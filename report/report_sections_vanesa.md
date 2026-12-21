# Report sections - research, data and documentation

## 1. Introduction

An electrocardiogram (ECG) records the electrical activity of the heart. Every heartbeat shows up as a small wave pattern, and doctors use the shape of this pattern and the time between beats to find arrhythmias, so beats or rhythms that are not normal.

Some arrhythmias are harmless, but others can be an early sign of serious heart problems. Many of them only happen from time to time, so patients often wear a Holter monitor that records the ECG for 24 hours or longer. One day of ECG has around 100 000 beats, and checking all of them by hand takes a lot of time. This is why automatic beat classification is useful.

In this project we classify single heartbeats from the MIT-BIH Arrhythmia Database into four AAMI classes: N (normal), S (supraventricular ectopic), V (ventricular ectopic) and F (fusion). The main research question is:

Why is evaluation on unseen patients harder than random beat splitting?

Beats from the same patient look very similar. If we split the beats randomly, the model sees beats of every test patient during training and the results look much better than they really are. In practice a model always has to work on a new patient, so we train and test on different patients.

## 2. Practical relevance

- Holter and wearable recordings are long, so an automatic system can mark the unusual beats and the doctor only has to check those parts.
- Ventricular beats (V) and supraventricular beats (S) can be linked to more serious heart problems, so missing them is the dangerous mistake. That is why we care most about sensitivity for these classes.
- Wearable devices like smart watches and patches can now record ECG, so there is more ECG data than doctors can look at.
- A model that only works on patients it already knows is not useful in a hospital. Testing on new patients shows how the model would actually behave.

Our system is a student project and it is not a medical device. It is meant as a helper that points to beats worth checking, not as something that makes a diagnosis.

## 3. Literature review

**Moody and Mark (2001)** describe how the MIT-BIH Arrhythmia Database was made and why it became the standard dataset for testing arrhythmia detectors. It was one of the first public ECG datasets with beat labels checked by cardiologists, and most papers in this field still use it. We use the same database.

**Goldberger et al. (2000)** describe PhysioNet, the website where MIT-BIH and many other physiological datasets are shared for free, together with software for reading them. We download the data from PhysioNet with the wfdb Python package.

**ANSI/AAMI EC57** is the standard for testing heart rhythm algorithms. It says how the MIT-BIH beat labels should be grouped into the classes N, S, V, F and Q, and that records with paced beats should be left out. We follow this grouping.

**de Chazal, O'Dwyer and Reilly (2004)** were the first to split MIT-BIH by patient into two halves, DS1 for training and DS2 for testing, with around 50 000 beats each. They used RR interval features and features of the beat shape with a linear discriminant classifier. On the test patients they got a sensitivity of 75.9% and a positive predictivity of 38.5% for S beats, and 77.7% and 81.9% for V beats. Their DS1/DS2 split is the one we use, and their results show that S beats are much harder than V beats.

**Llamedo and Martínez (2011)** chose a small set of features (RR intervals and some shape features) that keep working on new patients and even on other databases. They trained on MIT-BIH and also tested on different ECG databases. Their main point is that a model has to be tested on patients it has never seen, because the differences between patients are large. This is the same idea as our research question.

**Luz et al. (2016)** is a survey of ECG heartbeat classification. It goes through the full pipeline: preprocessing, finding the beats, features and classifiers. It explains the difference between the intra-patient scheme (random split, same patients in train and test) and the inter-patient scheme (different patients), and points out that results from the intra-patient scheme are too optimistic. They suggest that papers should follow the AAMI standard and the inter-patient split.

**Mondéjar-Guerra et al. (2019)** combine RR interval features with several kinds of shape features and combine several SVM classifiers into an ensemble. They test on the DS1/DS2 inter-patient split. This is close to our approach, because we also use RR and shape features with classical models (SVM, Random Forest, XGBoost).

**Hannun et al. (2019)** trained a deep neural network on 91 232 single-lead ECGs from 53 877 patients to recognise 12 rhythm classes. On the test set the network got an average F1 of 0.837, while the average cardiologist got 0.780. This shows that with a very large dataset automatic ECG analysis can reach the level of experts. Our dataset is much smaller, so we stay with classical models, which the project asks for first.

What we take from the literature:
- use the AAMI classes and leave out the paced records
- split by patient (DS1/DS2), never randomly by beats
- RR intervals are very important, especially for S beats
- report sensitivity and precision per class, not only accuracy, because N beats are the large majority

## 4. MIT-BIH Arrhythmia Database

### 4.1 Where the data comes from

- Source: PhysioNet, MIT-BIH Arrhythmia Database, version 1.0.0
- 48 recordings from 47 patients, every recording is about 30 minutes long
- records 201 and 202 come from the same patient
- 25 men aged 32 to 89 and 22 women aged 23 to 89
- the recordings are from Holter ECGs collected at the Beth Israel Hospital Arrhythmia Laboratory between 1975 and 1979, about 60% from inpatients and 40% from outpatients
- 23 recordings were picked at random from around 4 000 Holter recordings, the other 25 were picked on purpose because they have rare but important arrhythmias
- 2 leads per recording, sampled at 360 Hz with 11-bit resolution over a 10 mV range
- we only use lead MLII, which is the first lead in almost all records

### 4.2 Files

Every record has three files:
- `.hea` - header with the sampling rate, number of leads and basic info about the patient
- `.dat` - the signal
- `.atr` - the annotations made by the cardiologists: the position of every beat (R peak) and its label, plus some non-beat annotations like rhythm changes and noise

We read them with the `wfdb` package (`rdrecord` and `rdann`). The whole database is around 100 MB, so it is not on GitHub. Running `01_data_processing.ipynb` downloads it to `data/raw` and creates `data/processed/beats.csv`.

### 4.3 What we use

- Records 102, 104, 107 and 217 have paced beats, so we leave them out like AAMI recommends. This leaves 44 records.
- We only keep annotations that are beats and remove rhythm, noise and other non-beat annotations.
- For every beat we cut a window around the R peak: 90 samples before (0.25 s) and 144 samples after (0.4 s), so 234 samples per beat.
- For every beat we also save the RR interval before and after the beat. The first and last beat of every record are skipped because one of the two RR intervals is missing.
- We save the record number, so we always know which patient a beat comes from.

### 4.4 Train and test split

We use the inter-patient split from de Chazal et al. (2004):

- DS1 (train): 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230
- DS2 (test): 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234

Number of beats after preprocessing:

| set | records | N | S | V | F | total |
|---|---|---|---|---|---|---|
| DS1 | 22 | 45 824 | 943 | 3 788 | 414 | 50 969 |
| DS2 | 22 | 44 218 | 1 836 | 3 219 | 388 | 49 661 |
| total | 44 | 90 042 | 2 779 | 7 007 | 802 | 100 630 |

The data is very unbalanced: about 89% of the beats are N and F beats are less than 1%. The classes are also not spread evenly over the patients, some patients have a lot of one class and almost none of the others.

One problem with this split is that record 201 is in DS1 and record 202 is in DS2, but they are from the same patient, so the split is not 100% patient-disjoint. In `08_methodology_audit.ipynb` we propose a test set without record 202 (DS2 then has 21 records and 47 527 beats). We still report the full DS2 too, because that is what other papers use.

## 5. AAMI classes and annotation quality

### 5.1 AAMI classes

MIT-BIH has more than 15 different beat labels. The AAMI EC57 standard groups them into 5 classes:

| AAMI class | meaning | MIT-BIH labels |
|---|---|---|
| N | normal and bundle branch block beats | N, L, R, e, j |
| S | supraventricular ectopic beats | A, a, J, S |
| V | ventricular ectopic beats | V, E |
| F | fusion of ventricular and normal beat | F |
| Q | paced and unclassifiable beats | /, f, Q |

After removing the paced records the Q class has almost no beats left, so we removed it and work with 4 classes (N, S, V, F).

What the classes look like:
- S beats come too early, but their shape is almost the same as a normal beat. This is why they are the hardest class and why RR intervals matter so much for them.
- V beats have a wide and very different shape, so they are easier to find.
- F beats are a mix of a normal and a V beat, so they look like something in between and are easy to confuse with both.

### 5.2 Annotation quality

- The beats were first labelled by an automatic detector. Then two cardiologists checked every recording independently and corrected the beat positions and labels. When they did not agree, they decided together (consensus). So the labels are of good quality and that is why the database is used as a reference.
- The labels are still made by people, and some beats are hard to label even for experts, especially S beats and F beats. Some labels can be wrong or debatable.
- We use the R peak positions from the annotations to cut the beats. A real system would first have to find the beats itself, so it would make some extra mistakes that our project does not include.
- The labels are per beat, not per record. Our target is the class of a single beat, not a diagnosis for the whole patient.
- The recordings are from the 1970s and contain noise and baseline wander in some places. We do not filter the signal, we only subtract the mean of each beat in the features.

## 6. Preprocessing and feature engineering

### 6.1 Preprocessing (01_data_processing.ipynb)

1. Download the database with wfdb if it is not already in `data/raw`.
2. Remove the four paced records.
3. Read lead MLII and the annotations of every record.
4. Keep only beat annotations and map them to AAMI classes.
5. Cut the 234-sample window around every R peak and compute RR before and RR after.
6. Put all beats in one table with the record number, set (train or test), label, the two RR intervals and the 234 samples.
7. Remove class Q.
8. Save everything to `data/processed/beats.csv`.

### 6.2 Features for the baseline

The Dummy and Logistic Regression models use the raw features: the two RR intervals in seconds and the 234 samples of the beat, so 236 features. These are scaled with StandardScaler, because the RR intervals are in seconds and the samples in mV.

### 6.3 The 43 features (random_forest_features.py)

The baseline showed that the raw features have two problems: the beats have different offsets, and a "short" RR in seconds for one patient can be normal for another. So for SVM, Random Forest and XGBoost we made 43 features:

- 2 RR features: `rr_prev` and `rr_next` in seconds
- 2 relative RR features: `rr_prev` and `rr_next` divided by the average of up to 20 earlier RR intervals of the same record. A value below 1 means the beat came earlier than usual for this patient. This only uses the RR intervals, not the labels, so it can also be done on a new patient. The average restarts for every record, and the first beat uses its own `rr_prev`.
- 39 shape features: we subtract the mean from every 234-sample window (to remove the offset) and then take the average of every block of 6 samples. This gives 39 values that still describe the shape of the beat but with less noise and fewer features.

2 + 2 + 39 = 43 features.

Two things to keep in mind:
- `rr_next` needs the next beat, so the model is not real-time, it is always one beat behind.
- The features are computed in the order of the beats in time, so the beats of a new record have to be in the same order before calling `predict`.

## 7. Baseline models

All baseline models are trained on DS1 and tested on DS2 (02_baseline.ipynb).

### 7.1 Why accuracy is not enough

About 89% of the beats are N, so a model that always says N already has 89% accuracy. That's why we look at sensitivity, specificity, precision and F1 for every class, and use macro F1 (the average F1 of the 4 classes) to compare models. For logistic regression we also compute PR-AUC per class.

### 7.2 Dummy classifier

The dummy model (`DummyClassifier(strategy="most_frequent")`) ignores the input and always predicts the most common class, N. It is not a real model, it shows the lowest score every other model has to beat.

Results on DS2: accuracy 0.890, macro F1 0.236. It never finds a single S, V or F beat, so the sensitivity for these classes is 0. This shows very clearly that accuracy alone means nothing on this data.

### 7.3 Logistic Regression

Logistic regression is a linear model. For every class it computes a weighted sum of the features and turns it into a probability, and it predicts the class with the highest probability. It is simple, fast and easy to explain, so it is a good first real model. We put StandardScaler and LogisticRegression (max_iter=2000) into one Pipeline.

We trained two versions:

| model | accuracy | macro F1 | sens S | sens V | sens F | prec S | prec V |
|---|---|---|---|---|---|---|---|
| Dummy (always N) | 0.890 | 0.236 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| LogReg | 0.924 | 0.497 | 0.026 | 0.651 | 0.245 | 0.094 | 0.849 |
| LogReg balanced | 0.682 | 0.397 | 0.273 | 0.675 | 0.670 | 0.223 | 0.371 |

- Without class weights V beats are found quite well, but S beats almost never: more than 90% of them are predicted as N.
- With `class_weight="balanced"` a mistake on a rare class costs more, so the model finds more S and F beats. But now around 30% of the N beats are predicted wrong, most of them as F. Because there are so many N beats, the precision of the other classes drops and the macro F1 goes down. The class weights move the errors, they don't remove them.
- The PR-AUC of every class is better than random, so the model learns something, but a linear model on the raw beat is not enough. This is why we made the 43 features and moved on to SVM, Random Forest and XGBoost.

Note: the baseline was tested on the full DS2 before we noticed the 201/202 problem, so DS2 is no longer a completely untouched test set.

## 8. Licenses, privacy and data representativeness

### 8.1 Licenses

- The MIT-BIH Arrhythmia Database is shared on PhysioNet under the Open Data Commons Attribution License v1.0. We can use, share and change the data, but we have to cite it. The required citations are Moody and Mark (2001), the dataset itself (Moody and Mark, 2005, PhysioNet) and the PhysioNet citation.
- We do not upload the raw data to GitHub, the notebook downloads it from PhysioNet. This also keeps the repo small.
- The software we use is open source: wfdb, NumPy, pandas, matplotlib and scikit-learn (scikit-learn uses the BSD license).

### 8.2 Privacy

- The data is public and anonymous. Records only have a number, and the header files only have basic info like age and sex, no names or other personal data.
- We only use the record number to keep the beats of the same patient together, never to identify anyone.
- If the model was used on new patients, their ECGs would be health data, which is sensitive personal data under GDPR. Then consent, secure storage and anonymisation would be needed. Our project only uses the public data.

### 8.3 Data representativeness and bias

- Only 47 patients, which is very little. A model trained on 22 patients cannot cover all the differences between people.
- The recordings are from one hospital in the USA, from 1975 to 1979. ECG devices, patients and treatments have changed since then.
- About 60% of the recordings are from inpatients, so the patients are sicker than the normal population.
- 25 of the 48 recordings were picked on purpose because they have rare arrhythmias, so the class counts are not the same as in real life.
- We only have age and sex for the patients, so we cannot check if the model works equally well for different groups of people.
- Only lead MLII is used, so the model might not work on ECGs from other leads or from wearable devices.
- The classes are spread unevenly over the patients. A few patients have most of the S or V beats, so results depend a lot on which patients end up in the test set.
- We use the R peak positions from the cardiologists, and `rr_next` needs the next beat. The system has not been tested in real time or in a clinic, and the results should not be presented as real clinical validation.

## References

1. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine. 2001;20(3):45-50.
2. Moody GB, Mark RG. MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet. 2005. https://physionet.org/content/mitdb/1.0.0/
3. Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. Circulation. 2000;101(23):e215-e220.
4. ANSI/AAMI EC57. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms. Association for the Advancement of Medical Instrumentation.
5. de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Transactions on Biomedical Engineering. 2004;51(7):1196-1206.
6. Llamedo M, Martínez JP. Heartbeat classification using feature selection driven by database generalization criteria. IEEE Transactions on Biomedical Engineering. 2011;58(3):616-625.
7. Luz EJS, Schwartz WR, Cámara-Chávez G, Menotti D. ECG-based heartbeat classification for arrhythmia detection: a survey. Computer Methods and Programs in Biomedicine. 2016;127:144-164.
8. Mondéjar-Guerra V, Novo J, Rouco J, Penedo MG, Ortega M. Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers. Biomedical Signal Processing and Control. 2019;47:41-48.
9. Hannun AY, Rajpurkar P, Haghpanahi M, Tison GH, Bourn C, Turakhia MP, Ng AY. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. Nature Medicine. 2019;25(1):65-69.
