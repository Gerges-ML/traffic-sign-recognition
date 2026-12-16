import numpy as np
import pytest
from PIL import Image

from data.data_preprocessing import IMAGE_SIZE, load_data, preprocess_image


def test_preprocess_image_converts_modes_and_returns_fixed_rgb_shape():
    image = Image.new("RGBA", (4, 3), (12, 34, 56, 78))

    result = preprocess_image(image)

    expected = np.asarray(
        image.convert("RGB").resize(IMAGE_SIZE), dtype=np.uint8
    ).reshape(-1)
    assert result.shape == (15 * 15 * 3,)
    np.testing.assert_array_equal(result, expected)


def test_load_data_uses_shared_preprocessing_and_skips_non_images(tmp_path):
    for class_id in range(2):
        class_dir = tmp_path / "Train" / str(class_id)
        class_dir.mkdir(parents=True)
        Image.new("L", (4, 4), class_id * 100).save(class_dir / "a.png")
        Image.new("RGB", (4, 4), (class_id, 2, 3)).save(class_dir / "b.png")
        (class_dir / "GT.csv").write_text("ignored")

    data, labels = load_data(tmp_path, classes=2)

    assert data.shape == (4, 15 * 15 * 3)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    assert data.dtype == np.uint8


def test_load_data_reports_missing_or_insufficient_class_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="Training directory"):
        load_data(tmp_path, classes=2)

    class_dir = tmp_path / "Train" / "0"
    class_dir.mkdir(parents=True)
    Image.new("RGB", (2, 2)).save(class_dir / "only.png")
    (tmp_path / "Train" / "1").mkdir()

    with pytest.raises(ValueError, match="at least two"):
        load_data(tmp_path, classes=2)
