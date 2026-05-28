import cv2
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detect_mat import extract_white_mask, perspective_correct, ScaleLineTracker


def test_extract_white_mask_finds_white_on_green():
    """White pixels should be detected on a green background."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:] = [0, 128, 0]  # green in BGR
    img[45:55, :] = [255, 255, 255]  # white stripe at rows 45-55

    mask = extract_white_mask(img)

    # White stripe (10 rows x 200 cols) should produce substantial mask response
    assert np.sum(mask[45:55, :]) > 0.5 * 10 * 200 * 255, "White stripe should be mostly detected"
    # Green background and gap rows should not be detected
    assert np.sum(mask[0:44, :]) == 0, "Green background should not be detected"


def test_extract_white_mask_rejects_colored_regions():
    """Non-white colored regions should not pass the filter."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:] = [0, 0, 200]  # red in BGR
    img[45:55, :] = [255, 255, 255]

    mask = extract_white_mask(img)
    # White stripe should still be detected
    assert np.sum(mask[45:55, :]) > 0, "White stripe should be detected"
    # Red background should not be detected
    assert np.sum(mask[0:44, :]) == 0, "Red should not be detected as white"


def test_perspective_correct_rectifies_quadrilateral():
    """A trapezoid should be corrected to a rectangle."""
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    img[:] = [0, 128, 0]

    # Draw a horizontal line in the middle
    img[195:205, 100:500] = [255, 255, 255]

    # Define a trapezoidal source region (simulating perspective)
    src_corners = np.array([
        [150, 100],  # top-left
        [450, 100],  # top-right
        [500, 300],  # bottom-right
        [100, 300],  # bottom-left
    ], dtype=np.float32)

    output_w, output_h = 400, 300
    warped, M = perspective_correct(img, src_corners, output_w, output_h)

    assert warped.shape == (output_h, output_w, 3)
    assert M.shape == (3, 3)


def test_tracker_smooths_results():
    """Tracker should return median of recent detections."""
    tracker = ScaleLineTracker(window_size=5)

    # Feed in noisy detections with one outlier
    for _ in range(4):
        tracker.update([(100, 50.0), (200, 60.0)])
    tracker.update([(100, 50.0), (999, 999.0)])  # outlier

    result = tracker.get_stable()
    values = [v for _, v in result]
    assert 999.0 not in values, "Outlier should be filtered out"
    assert abs(values[0] - 50.0) < 1.0
