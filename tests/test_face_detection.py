import numpy as np
import pytest

from face_detection import detect


class FakeCascade:
    def detectMultiScale(self, image, scaleFactor, minNeighbors):
        return [(1, 2, 3, 4)]


def test_detect_passes_expected_parameters():
    image = np.zeros((20, 20), dtype=np.uint8)
    assert detect(image, FakeCascade()) == [(1, 2, 3, 4)]


def test_detect_rejects_empty_image():
    with pytest.raises(ValueError):
        detect(np.empty((0, 0), dtype=np.uint8), FakeCascade())
