import pickle
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, current_app, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from .data_preprocessing import IMAGE_SIZE, preprocess_image

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "svm_model.joblib"
SCALER_PATH = PROJECT_DIR / "scaler.joblib"
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

CLASS_LABELS = {
    0: 'Speed limit (20km/h)',
    1: 'Speed limit (30km/h)',
    2: 'Speed limit (50km/h)',
    3: 'Speed limit (60km/h)',
    4: 'Speed limit (70km/h)',
    5: 'Speed limit (80km/h)',
    6: 'End of speed limit (80km/h)',
    7: 'Speed limit (100km/h)',
    8: 'Speed limit (120km/h)',
    9: 'No passing',
    10: 'No passing for vehicles over 3.5 metric tons',
    11: 'Right-of-way at the next intersection',
    12: 'Priority road',
    13: 'Yield',
    14: 'Stop',
    15: 'No vehicles',
    16: 'Vehicles over 3.5 metric tons prohibited',
    17: 'No entry',
    18: 'General caution',
    19: 'Dangerous curve to the left',
    20: 'Dangerous curve to the right',
    21: 'Double curve',
    22: 'Bumpy road',
    23: 'Slippery road',
    24: 'Road narrows on the right',
    25: 'Road work',
    26: 'Traffic signals',
    27: 'Pedestrians',
    28: 'Children crossing',
    29: 'Bicycles crossing',
    30: 'Beware of ice/snow',
    31: 'Wild animals crossing',
    32: 'End of all speed and passing limits',
    33: 'Turn right ahead',
    34: 'Turn left ahead',
    35: 'Ahead only',
    36: 'Go straight or right',
    37: 'Go straight or left',
    38: 'Keep right',
    39: 'Keep left',
    40: 'Roundabout mandatory',
    41: 'End of no passing',
    42: 'End of no passing by vehicles over 3.5 metric tons'

}


def create_app(model=None, scaler=None):
    if (model is None) != (scaler is None):
        raise ValueError("model and scaler must be supplied together")

    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,
        MODEL_PATH=MODEL_PATH,
        SCALER_PATH=SCALER_PATH,
        MODEL=model,
        SCALER=scaler,
    )

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"error": "Image file is too large."}), 413

    @app.route("/upload", methods=["POST"])
    def upload():
        if "file" not in request.files:
            return jsonify({"error": "No file part"}), 400

        uploaded_file = request.files["file"]
        if not uploaded_file.filename:
            return jsonify({"error": "No selected file"}), 400
        if Path(uploaded_file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            return jsonify({"error": "Unsupported image type"}), 400

        try:
            with Image.open(uploaded_file.stream) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    return jsonify({"error": "Image dimensions are too large"}), 400
                image_array = preprocess_image(image, IMAGE_SIZE).reshape(1, -1)
        except (
            Image.DecompressionBombError,
            UnidentifiedImageError,
            OSError,
            ValueError,
        ):
            return jsonify({"error": "Invalid or unsupported image"}), 400

        model = app.config["MODEL"]
        scaler = app.config["SCALER"]
        if model is None:
            try:
                model = joblib.load(app.config["MODEL_PATH"])
                scaler = joblib.load(app.config["SCALER_PATH"])
            except FileNotFoundError:
                current_app.logger.error(
                    "Model artifacts are missing; train the model before serving predictions."
                )
                return jsonify({"error": "Model artifacts are unavailable"}), 503
            except (
                AttributeError,
                EOFError,
                ImportError,
                OSError,
                pickle.UnpicklingError,
                ValueError,
            ):
                current_app.logger.exception("Could not load model artifacts")
                return jsonify({"error": "Model artifacts could not be loaded"}), 503
            app.config["MODEL"] = model
            app.config["SCALER"] = scaler

        try:
            prediction = model.predict(scaler.transform(image_array))[0]
        except (AttributeError, TypeError, ValueError):
            current_app.logger.exception("Model prediction failed")
            return jsonify({"error": "Could not process this image"}), 500

        class_id = int(prediction)
        return jsonify(
            {"prediction": CLASS_LABELS.get(class_id, f"Class {class_id}")}
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
