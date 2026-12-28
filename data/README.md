# ECG data

Run [01_data_processing.ipynb](../notebooks/01_data_processing.ipynb) using the [project environment](../README.md#run-locally). The notebook downloads the [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/) from PhysioNet and creates `data/raw/` and `data/processed/beats.csv` locally. Both are ignored by Git.

The table contains 100,630 labelled beats from 44 recordings. Keep rows in time order within each recording for timing and context features. DS1 contains 50,969 beats. Published DS2 has 49,661. The common test set removes record 202 because the same patient contributed training record 201. See [partition counts](../report/methodology_partition_counts.csv) and the [database directory](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm).

Credit goes to G. B. Moody and R. G. Mark, MIT-BIH Arrhythmia Database, PhysioNet. The data use the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). Generated HTML files embed signal data and are also excluded from Git.
