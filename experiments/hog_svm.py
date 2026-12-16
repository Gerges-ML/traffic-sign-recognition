"""Follow-up experiment: HOG features + RBF SVM, scored on the official GTSRB test set.

Does not change the web app or the baseline pipeline.

    pip install scikit-image
    python -m experiments.hog_svm --dataset-dir /path/to/gtsrb
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.exposure import equalize_adapthist
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC


def features(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((32, 32)))
    return hog(
        equalize_adapthist(gray),
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
    ).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    root = parser.parse_args().dataset_dir

    # Same per-class cap as the baseline, so both see the same training images.
    train, labels = [], []
    for class_id in range(43):
        paths = sorted((root / "Train" / str(class_id)).glob("*.png"))[:1000]
        train += [features(p) for p in paths]
        labels += [class_id] * len(paths)

    with open(root / "Test.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    test = np.stack([features(root / row["Path"]) for row in rows])
    truth = [int(row["ClassId"]) for row in rows]

    model = SVC(kernel="rbf", C=10).fit(np.stack(train), labels)
    predicted = model.predict(test)
    print(f"test accuracy: {accuracy_score(truth, predicted):.4f}")
    print(f"test macro F1: {f1_score(truth, predicted, average='macro'):.4f}")


if __name__ == "__main__":
    main()
