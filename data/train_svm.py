import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def train_svm_model(data, labels, test_size=0.2, random_state=42):
    if not isinstance(test_size, (int, float)) or not 0 < test_size < 1:
        raise ValueError("test_size must be greater than zero and less than one")

    data = np.asarray(data)
    labels = np.asarray(labels)
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError("data must be a non-empty 2D array")
    if labels.ndim != 1 or len(data) != len(labels):
        raise ValueError("labels must be a 1D array matching the number of samples")

    classes, class_counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise ValueError("at least two classes are required to train an SVM")
    if np.any(class_counts < 2):
        raise ValueError("each class must contain at least two samples")

    test_count = int(np.ceil(len(labels) * test_size))
    if test_count < len(classes) or len(labels) - test_count < len(classes):
        raise ValueError("not enough samples for a stratified train/test split")

    X_train, X_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = SVC(kernel="rbf")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print("SVM training complete.")
    return model, scaler, X_test, y_test, y_pred
