"""Run HSV/HOG feature and k-NN/SVM experiments on a class-folder dataset.

This is a clean reproducible implementation. Confirm its parameters against
 the original Colab notebook before claiming exact numerical reproduction.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_many
from model import make_classifier
from prepare_data import load_image_paths, split_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data/raw')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    paths, labels = load_image_paths(args.data_dir)
    x_train_paths, x_test_paths, y_train, y_test = split_paths(
        paths, labels, args.test_size, args.seed
    )
    rows = []
    for bins in (8, 16):
        for feature_name in ('HSV', 'HOG', 'HSV + HOG'):
            for classifier_name in ('k-NN', 'SVM'):
                x_train = extract_many(x_train_paths, feature_name, bins)
                x_test = extract_many(x_test_paths, feature_name, bins)
                model = make_classifier(classifier_name, args.seed)
                model.fit(x_train, y_train)
                prediction = model.predict(x_test)
                accuracy = accuracy_score(y_test, prediction)
                rows.append({
                    'Bins': bins, 'Features': feature_name,
                    'Classifier': classifier_name, 'Accuracy': accuracy,
                    'Time (seconds)': None, 'Accuracy (%)': round(accuracy * 100, 2)
                })
                print(f'{bins:>2} bins | {feature_name:<10} | {classifier_name:<4} | {accuracy*100:.2f}%')

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / 'reproduced_accuracy_results.csv'
    pd.DataFrame(rows).to_csv(result_path, index=False)
    print(f'Wrote {result_path}')


if __name__ == '__main__':
    main()
