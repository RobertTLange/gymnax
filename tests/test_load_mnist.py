"""Regression tests for the MNIST loader."""

import gzip
import struct

import numpy as np

from gymnax.utils import load_mnist


def write_images(path, images):
    num, rows, cols = images.shape
    with gzip.open(path, "wb") as fh:
        fh.write(struct.pack(">IIII", 2051, num, rows, cols))
        fh.write(images.tobytes())


def write_labels(path, labels):
    with gzip.open(path, "wb") as fh:
        fh.write(struct.pack(">II", 2049, len(labels)))
        fh.write(labels.tobytes())


def test_bright_pixels_keep_their_unsigned_value(tmp_path):
    """Pixel bytes above 127 are not wrapped to negative values."""
    images = np.array([[[0, 127], [128, 255]]], dtype=np.uint8)
    labels = np.array([3], dtype=np.uint8)
    for prefix in ("train", "t10k"):
        write_images(tmp_path / f"{prefix}-images-idx3-ubyte.gz", images)
        write_labels(tmp_path / f"{prefix}-labels-idx1-ubyte.gz", labels)

    (train_images, train_labels), (test_images, test_labels) = load_mnist.load_mnist(
        str(tmp_path)
    )

    for split_images, split_labels in (
        (train_images, train_labels),
        (test_images, test_labels),
    ):
        assert split_images.dtype == np.uint8
        assert split_images.min() >= 0
        np.testing.assert_array_equal(split_images, images)
        np.testing.assert_array_equal(split_labels, labels)
