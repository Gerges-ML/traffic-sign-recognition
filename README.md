# 🚦 AI-Based Traffic Sign Recognition System

A six-person project that classifies German traffic signs with a Support Vector Machine (SVM) and provides a Flask upload interface. The repository contains the training and inference code, but does not include the GTSRB training dataset or generated model artifacts.

## Project structure

```text
traffic-sign-recognition/
├── data/
│   ├── Traffic_app.py          # Flask application and /upload endpoint
│   ├── data_preprocessing.py   # Shared image preprocessing and dataset loading
│   ├── evaluate_model.py       # Classification report and confusion-matrix display
│   ├── main.py                 # Training pipeline entry point
│   ├── save_model.py           # Saves the fitted SVM and scaler
│   ├── train_svm.py            # Split, scaling, and SVM training
│   ├── static/css/main.css
│   └── templates/
├── tests/                      # Unit and Flask route tests
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

The ignored `data/Train/` directory and generated `data/svm_model.joblib` and `data/scaler.joblib` files are created locally; they are not included in this repository.

## Requirements and setup

Python 3.10 or later is required. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux. Install the project and test dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

## Dataset

Obtain the German Traffic Sign Recognition Benchmark (GTSRB) dataset from a source whose terms permit your intended use. The original project linked to the [Kaggle GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign); verify its license and redistribution terms yourself.

Place the training images in this structure:

```text
data/Train/0/
data/Train/1/
...
data/Train/42/
```

Each class directory must contain at least two supported image files (`.bmp`, `.jpeg`, `.jpg`, `.png`, or `.ppm`); the stratified holdout split also needs enough samples across all classes. Training images are read in sorted filename order, converted to RGB, resized to 15×15, and flattened. Dataset files, CSV files, and model artifacts are excluded by `.gitignore`; do not commit the original dataset unless its license and redistribution permissions have been verified.

## Train and evaluate

From the repository root, run:

```bash
python -m data.main
```

By default, the command expects `data/Train/`. To use another directory containing `Train/`, pass it explicitly:

```bash
python -m data.main --dataset-dir "/path/to/dataset"
```

The pipeline makes a stratified 80/20 split, fits `StandardScaler` on the training partition only, trains an RBF-kernel SVM, prints evaluation metrics, displays a confusion matrix, and writes the fitted model and scaler to `data/`. The same RGB conversion, 15×15 resize, and flattening helper is used during Flask inference; the saved training scaler is applied to uploaded images.

Full GTSRB training has not been run here; the tests exercise only a small synthetic dataset. No accuracy or other performance result is claimed. The tracked `data/confusion matrix.png` is retained as an existing project asset; its provenance and results have not been independently verified.

## Run the web application

After generating both model artifacts by training, run from the repository root:

```bash
python -m data.Traffic_app
```

Open `http://127.0.0.1:5000`. The page accepts PNG and JPEG uploads up to 5 MB. The `POST /upload` endpoint accepts the file in the `file` form field and returns JSON, for example:

```json
{"prediction": "Speed limit (70km/h)"}
```

If model artifacts are missing or commonly unreadable, the prediction endpoint returns a service-unavailable response rather than loading nonexistent files at import time. Only load model artifacts you trust: joblib model files can execute code when loaded.

## Tests

Run the unit and Flask route tests with:

```bash
python -m pytest
```

The tests use synthetic images and test doubles; they do not require the GTSRB dataset or claim to validate model accuracy. GitHub Actions runs this lightweight suite on Python 3.10 and 3.12.

## Team

All six original team credits are retained:

- Hassan khalaf hassan
- Siraj Al-Din Asim
- Girgis Imad Rizk
- Ahmed Saleh Mohammed
- Basil Amin Mohammed Ahmed
- Ahmed Nasser Arman

**ML pipeline contribution — Gerges-ML:** data preprocessing, SVM training, evaluation, and model serialization, as one contribution within the six-person team project.

## Future improvements

- Add image augmentation.
- Explore calibrated confidence scores.
- Deploy the application after validating the dataset and model artifacts.
