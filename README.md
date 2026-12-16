<div align="center">

<img src="docs/images/banner.svg" alt="Traffic Sign Recognition" width="100%">

[![CI](https://github.com/Gerges-ML/traffic-sign-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/Gerges-ML/traffic-sign-recognition/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20app-000000?logo=flask)

**An end-to-end image classification project: data loading, training, evaluation,<br>model serialization and a web app for predictions.**

[Demo](#demo) · [Results](#results) · [Architecture](#architecture) · [Quick start](#quick-start) · [Team](#team)

</div>

## Problem and solution

**Problem:** driver-assistance systems must recognize road signs under changing light, blur and low resolution.

**Solution:** a classical machine learning pipeline that classifies the 43 classes of the German Traffic Sign Recognition Benchmark (GTSRB), served through a Flask upload app.

## Demo

![Web app predicting a Stop sign](docs/images/app.png)

<sub>A real prediction by the trained baseline model on a test image. This is one correct example; see Results for overall performance.</sub>

## Results

Both models were trained on up to 1,000 images per class (27,499 images in total) and scored on the 12,630 images of the official test set.

| Model | Features | Test accuracy | Test macro F1 |
|---|---|---:|---:|
| Baseline (used by the app) | 15×15 RGB pixels | 61.4% | 0.578 |
| Follow-up experiment | 32×32 HOG with contrast equalization | **90.6%** | **0.895** |

### What the evaluation showed

The baseline scores **85.7%** on the random 80/20 split of the training folder, but only **61.4%** on the official test set. GTSRB training images come in sequences of near-identical frames of the same physical sign. A random split places frames from one sequence on both sides, so the validation score is optimistic.

The follow-up replaces raw pixels with shape-based HOG features. It changes resolution, color, contrast and the SVM `C` value together, so the gain is not attributable to any single change. It ran as one fixed configuration, without tuning on the test set.

<details>
<summary><b>Baseline error analysis</b></summary>

![Baseline confusion matrix](docs/images/confusion_matrix.png)

| True sign | Often predicted as | Share of true class |
|---|---|---:|
| End of all speed and passing limits | End of speed limit (80km/h) | 48% |
| Speed limit (70km/h) | Speed limit (120km/h) | 37% |
| Speed limit (20km/h) | Speed limit (30km/h) | 35% |
| Double curve | Slippery road | 32% |
| Beware of ice/snow | Wild animals crossing | 32% |

These pairs share their outline and colors and differ in small inner details, which are hard to keep at 15×15 pixels.

</details>

## Architecture

```mermaid
flowchart LR
    D[("GTSRB<br>Train/0-42")] --> P["Shared preprocessing"]
    P --> T["Scaler + RBF SVM"]
    T --> E["Evaluation"]
    T --> A[("joblib artifacts")]
    U["Uploaded image"] --> F["Flask /upload"]
    F --> P2["Same preprocessing"]
    P2 --> A
    A --> R["Predicted sign"]
```

## Engineering decisions

- **One preprocessing function** serves training and inference, which prevents mismatch between the two.
- **The scaler is fitted on training data only**, and a test verifies it.
- **The app factory accepts an injected model**, so routes are tested without training.
- **Uploads are checked** for type, file size and pixel dimensions.
- **Missing model files return HTTP 503** instead of crashing at startup.

## Quick start

```bash
git clone https://github.com/Gerges-ML/traffic-sign-recognition.git
cd traffic-sign-recognition
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Download [GTSRB](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) (check its terms) and place the class folders in `data/Train/0` … `data/Train/42`.

```bash
python -m data.main              # train, evaluate, save the model
python -m data.Traffic_app       # open http://127.0.0.1:5000
python -m pytest                 # run tests, no dataset needed
```

To run the HOG experiment, which also needs `Test/` and `Test.csv`:

```bash
pip install scikit-image
python -m experiments.hog_svm --dataset-dir /path/to/gtsrb
```

Training RBF SVMs on this many images takes several minutes on a single CPU core. Only load `joblib` files you trust, because loading them can execute code.

## Project structure

```text
.
├── data/              # Pipeline code and Flask app
│   ├── templates/
│   └── static/
├── experiments/       # HOG + SVM follow-up
├── tests/             # Unit and route tests
├── docs/images/
└── requirements*.txt
```

## Limitations and next steps

- The app still serves the baseline model; moving it to the HOG pipeline is the main next step.
- Validation should split by image sequence, not by single frame.
- The classifier always returns one of 43 classes, even for an image that is not a sign.
- It classifies cropped signs and does not locate signs in a road scene.

## Team

A six-person team project:

- Gerges Emad Rizk
- Hassan khalaf hassan
- Siraj Al-Din Asim
- Ahmed Saleh Mohammed
- Basil Amin Mohammed Ahmed
- Ahmed Nasser Arman

**Gerges-ML's contribution:** data preprocessing, SVM training, evaluation and model serialization.
