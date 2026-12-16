from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = (15, 15)
SUPPORTED_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".ppm"}


def preprocess_image(image, image_size=IMAGE_SIZE):
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image")
    if (
        len(image_size) != 2
        or any(not isinstance(dimension, int) or dimension <= 0 for dimension in image_size)
    ):
        raise ValueError("image_size must contain two positive integers")

    resized = image.convert("RGB").resize(image_size)
    return np.asarray(resized, dtype=np.uint8).reshape(-1)


def load_data(
    project_dir,
    classes=43,
    image_size=IMAGE_SIZE,
    max_images_per_class=1000,
):
    if not isinstance(classes, int) or classes < 2:
        raise ValueError("classes must be an integer greater than one")
    if (
        max_images_per_class is not None
        and (
            not isinstance(max_images_per_class, int)
            or max_images_per_class < 1
        )
    ):
        raise ValueError("max_images_per_class must be a positive integer or None")

    train_dir = Path(project_dir) / "Train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    data = []
    labels = []

    for class_id in range(classes):
        class_dir = train_dir / str(class_id)
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")

        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        if max_images_per_class is not None:
            image_paths = image_paths[:max_images_per_class]
        if len(image_paths) < 2:
            raise ValueError(
                f"Class {class_id} must contain at least two supported images"
            )

        for image_path in image_paths:
            try:
                with Image.open(image_path) as image:
                    data.append(preprocess_image(image, image_size))
            except OSError as error:
                raise ValueError(f"Could not load image: {image_path}") from error
            labels.append(class_id)

    return np.stack(data), np.asarray(labels, dtype=np.int64)
