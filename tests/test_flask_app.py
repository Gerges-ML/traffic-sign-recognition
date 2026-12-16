from io import BytesIO

import numpy as np
from PIL import Image

from data.Traffic_app import create_app
from data.data_preprocessing import preprocess_image
from data.save_model import save_model
from data.train_svm import train_svm_model


class IdentityScaler:
    def __init__(self):
        self.transformed = None

    def transform(self, values):
        self.transformed = values.copy()
        return values


class FixedModel:
    def predict(self, values):
        assert values.shape == (1, 15 * 15 * 3)
        return np.array([4])


def image_upload(filename="sign.png", image_mode="RGBA", color=10):
    image = Image.new(image_mode, (5, 5), color)
    stream = BytesIO()
    image.save(stream, format="PNG")
    stream.seek(0)
    return stream, filename


def test_flask_page_and_prediction_use_shared_preprocessing():
    scaler = IdentityScaler()
    app = create_app(model=FixedModel(), scaler=scaler)
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/static/css/main.css").status_code == 200
    response = client.post(
        "/upload",
        data={"file": image_upload()},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.json == {"prediction": "Speed limit (70km/h)"}
    expected = preprocess_image(Image.new("RGBA", (5, 5), 10)).reshape(1, -1)
    np.testing.assert_array_equal(scaler.transformed, expected)


def test_flask_rejects_missing_invalid_and_unsupported_uploads():
    client = create_app(model=FixedModel(), scaler=IdentityScaler()).test_client()

    assert client.post("/upload").status_code == 400
    invalid = client.post(
        "/upload",
        data={"file": (BytesIO(b"not an image"), "sign.png")},
        content_type="multipart/form-data",
    )
    unsupported = client.post(
        "/upload",
        data={"file": (BytesIO(b"data"), "sign.gif")},
        content_type="multipart/form-data",
    )

    assert invalid.status_code == 400
    assert unsupported.status_code == 400


def test_flask_reports_missing_model_artifacts_without_exposing_traceback():
    response = create_app().test_client().post(
        "/upload",
        data={"file": image_upload()},
        content_type="multipart/form-data",
    )

    assert response.status_code == 503
    assert response.json == {"error": "Model artifacts are unavailable"}


def test_flask_enforces_upload_size_limit():
    app = create_app(model=FixedModel(), scaler=IdentityScaler())
    app.config["MAX_CONTENT_LENGTH"] = 10

    response = app.test_client().post(
        "/upload",
        data={"file": (BytesIO(b"x" * 100), "sign.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 413
    assert response.json == {"error": "Image file is too large."}


def test_synthetic_train_save_and_flask_prediction_round_trip(tmp_path):
    dark = preprocess_image(Image.new("RGB", (4, 4), (0, 0, 0)))
    bright = preprocess_image(Image.new("RGB", (4, 4), (255, 255, 255)))
    data = np.stack([dark] * 10 + [bright] * 10)
    labels = np.repeat([0, 1], 10)
    model, scaler, _, _, _ = train_svm_model(data, labels)
    save_model(model, scaler, tmp_path)

    app = create_app()
    app.config["MODEL_PATH"] = tmp_path / "svm_model.joblib"
    app.config["SCALER_PATH"] = tmp_path / "scaler.joblib"
    response = app.test_client().post(
        "/upload",
        data={"file": image_upload(image_mode="RGB", color=(255, 255, 255))},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.json == {"prediction": "Speed limit (30km/h)"}
