import joblib
from pathlib import Path


def save_model(svm_model, scaler, project_dir):
    project_dir = Path(project_dir)
    model_path = project_dir / "svm_model.joblib"
    joblib.dump(svm_model, model_path)
    print(f"Model saved at {model_path}")

    scaler_path = project_dir / "scaler.joblib"
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved at {scaler_path}")
