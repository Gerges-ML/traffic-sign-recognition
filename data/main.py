import argparse
import time
from pathlib import Path

from .data_preprocessing import IMAGE_SIZE, load_data
from .evaluate_model import evaluate_model
from .save_model import save_model
from .train_svm import train_svm_model

PROJECT_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Train the traffic-sign SVM.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_DIR,
        help="Directory containing Train/0 through Train/42 (default: data/)",
    )
    args = parser.parse_args()

    start = time.time()
    data, labels = load_data(
        args.dataset_dir,
        classes=43,
        image_size=IMAGE_SIZE,
        max_images_per_class=1000,
    )
    svm_model, scaler, X_test, y_test, y_pred = train_svm_model(data, labels)
    evaluate_model(y_test, y_pred)
    save_model(svm_model, scaler, PROJECT_DIR)
    print(f"Execution time: {time.time() - start:.2f} seconds")


if __name__ == "__main__":
    main()

