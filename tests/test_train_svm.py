import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data.train_svm import train_svm_model


def test_scaler_is_fitted_only_on_training_partition():
    data = np.arange(60, dtype=float).reshape(20, 3)
    labels = np.repeat([0, 1], 10)
    X_train, _, _, _ = train_test_split(
        data, labels, test_size=0.2, random_state=42, stratify=labels
    )

    _, scaler, _, _, _ = train_svm_model(data, labels)

    expected_scaler = StandardScaler().fit(X_train)
    np.testing.assert_allclose(scaler.mean_, expected_scaler.mean_)


@pytest.mark.parametrize(
    ("data", "labels", "message"),
    [
        (np.ones((4, 2)), np.array([0, 0, 0, 0]), "at least two classes"),
        (np.ones((3, 2)), np.array([0, 0, 1]), "at least two samples"),
        (np.ones((4, 2)), np.array([0, 0, 1]), "matching"),
    ],
)
def test_train_svm_rejects_invalid_inputs(data, labels, message):
    with pytest.raises(ValueError, match=message):
        train_svm_model(data, labels)


def test_train_svm_rejects_split_too_small_for_all_classes():
    data = np.arange(2 * 3 * 2, dtype=float).reshape(6, 2)
    labels = np.repeat([0, 1, 2], 2)

    with pytest.raises(ValueError, match="not enough samples"):
        train_svm_model(data, labels)
