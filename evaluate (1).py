"""Evaluate the highest-accuracy experiment and save its confusion matrix."""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix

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

    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    figures = root / 'figures'
    figures.mkdir(exist_ok=True)
    paths, labels = load_image_paths(args.data_dir)
    train_p, test_p, y_train, y_test = split_paths(paths, labels, args.test_size, args.seed)

    # Search the same feature/classifier grid as train.py; ties are resolved by
    # the first configuration encountered, making selection deterministic.
    best = None
    for bins in (8, 16):
        for feature_name in ('HSV', 'HOG', 'HSV + HOG'):
            for classifier_name in ('k-NN', 'SVM'):
                x_train = extract_many(train_p, feature_name, bins)
                x_test = extract_many(test_p, feature_name, bins)
                model = make_classifier(classifier_name, args.seed)
                model.fit(x_train, y_train)
                pred = model.predict(x_test)
                score = accuracy_score(y_test, pred)
                if best is None or score > best['accuracy']:
                    best = dict(bins=bins, features=feature_name,
                                classifier=classifier_name, accuracy=score,
                                model=model, prediction=pred)

    labels_order = sorted(set(y_test))
    cm = confusion_matrix(y_test, best['prediction'], labels=labels_order)
    pd.DataFrame(cm, index=labels_order, columns=labels_order).to_csv(root / 'reproduced_confusion_matrix.csv')
    report = classification_report(y_test, best['prediction'], zero_division=0)
    (root / 'classification_report.txt').write_text(
        f"Selected configuration: {best['bins']} bins, {best['features']}, {best['classifier']}\n"
        f"Accuracy: {best['accuracy']*100:.2f}%\n\n{report}", encoding='utf-8'
    )
    disp = ConfusionMatrixDisplay(cm, display_labels=labels_order)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, xticks_rotation=90, cmap='viridis', colorbar=True)
    ax.set_title('Confusion Matrix — Reproduced Run')
    fig.tight_layout()
    fig.savefig(figures / 'reproduced_confusion_matrix.png', dpi=200)
    plt.close(fig)
    print((root / 'classification_report.txt').read_text())


if __name__ == '__main__':
    main()
