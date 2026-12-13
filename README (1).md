# CV-016 — Image Classification Using HSV and HOG Features

**Student:** Yasmin Hadi Tahir  
**Project code:** CV-016  
**GitHub repository name:** `cv-016-yasmin-image-classification`

## Problem
This project evaluates image-classification pipelines using HSV colour-histogram features, HOG features, and their combination. The evaluated classifiers are k-nearest neighbours (k-NN) and support vector machines (SVM). The exported experiment results compare 8-bin and 16-bin configurations.

## Results supplied from the executed Google Colab notebook
The original exported results are preserved in `results/accuracy_results.csv` and `results/confusion_matrix.csv`.

| Features | Classifier | 8 bins | 16 bins |
|---|---:|---:|---:|
| HSV | k-NN | 100.00% | 100.00% |
| HSV | SVM | 100.00% | 100.00% |
| HOG | k-NN | 81.33% | 81.33% |
| HOG | SVM | 88.00% | 88.00% |
| HSV + HOG | k-NN | 86.00% | 91.33% |
| HSV + HOG | SVM | 90.00% | 93.33% |

The supplied confusion matrix contains 15 class labels and 150 evaluated samples (10 per class). Every sample is on the main diagonal, giving 150/150 correct predictions for the model represented by that matrix. The CSV export does not identify the model name, so this repository does not assign it to a particular classifier.

## Dataset
The CSV exports do not include the dataset's official name, source URL, image dimensions, or train/test split procedure. These details must be copied from the original notebook or dataset page before submission. Do not invent them. The data download helper accepts a dataset URL supplied by the user; it does not assume a particular public dataset.

Expected local folder structure for the reusable scripts:

```text
data/raw/<class-name>/<image-file>
```

Each class must have its own folder. Keep the actual dataset out of GitHub. The `.gitignore` file excludes `data/raw/` and model artifacts.

## Installation

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run from a fresh clone

1. Put the image dataset in `data/raw/`, with one folder per class. Alternatively, download an archive using the helper below.
2. If you have a dataset archive URL, run:

```bash
python data/download_dataset.py --url "PASTE_DATASET_ARCHIVE_URL" --output data/dataset.zip --extract-to data/raw
```

3. Run the experiment pipeline:

```bash
python src/train.py --data-dir data/raw --output-dir results --test-size 0.2 --seed 42
```

4. Evaluate the best pipeline selected by validation accuracy:

```bash
python src/evaluate.py --data-dir data/raw --output-dir results --test-size 0.2 --seed 42
```

**Reproduction note:** the commands above provide a clean, configurable implementation of the feature/classifier comparison. Exact reproduction of the exported Colab numbers requires the original notebook's dataset, split, preprocessing, HOG parameters, and classifier parameters. Those settings are not encoded in the two CSV result files. The preserved CSVs are the authoritative record of the supplied run; rerunning this repository may produce different metrics until the original settings are confirmed.

## Repository structure

```text
cv-016-yasmin-image-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── download_dataset.py
├── src/
│   ├── prepare_data.py
│   ├── features.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── README.md
├── results/
│   ├── accuracy_results.csv
│   ├── confusion_matrix.csv
│   └── figures/
│       ├── accuracy_comparison.png
│       └── confusion_matrix.png
└── report/
    └── report.pdf
```

## Citations
Add the dataset's official citation and cite any reused code or external implementation here before submission. The dataset identity and URL were not included in the supplied result exports.
