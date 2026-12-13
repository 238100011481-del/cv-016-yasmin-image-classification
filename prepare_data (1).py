"""Load images from class-named folders and create a reproducible split."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def load_image_paths(data_dir):
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f'Dataset directory not found: {root}')
    paths, labels = [], []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for file_path in sorted(class_dir.rglob('*')):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(str(file_path))
                labels.append(class_dir.name)
    if not paths:
        raise ValueError(f'No images found under {root}. Expected class subfolders.')
    return np.asarray(paths), np.asarray(labels)


def split_paths(paths, labels, test_size=0.2, seed=42):
    return train_test_split(
        paths, labels, test_size=test_size, random_state=seed,
        stratify=labels
    )
