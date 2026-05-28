import cv2
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detect_mat import extract_white_mask


def test_extract_white_mask_finds_white_on_green():
    """White pixels should be detected on a green background."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:] = [0, 128, 0]  # green in BGR
    img[45:55, :] = [255, 255, 255]  # white stripe at rows 45-55

    mask = extract_white_mask(img)

    assert np.sum(mask[45:55, :]) > 0, "White stripe should be detected"
    assert np.sum(mask[0:40, :]) == 0, "Green background should not be detected"


def test_extract_white_mask_rejects_colored_regions():
    """Non-white colored regions should not pass the filter."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:] = [0, 0, 200]  # red in BGR
    img[45:55, :] = [255, 255, 255]

    mask = extract_white_mask(img)
    assert np.sum(mask[0:40, :]) == 0, "Red should not be detected as white"
