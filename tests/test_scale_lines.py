import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from detect_mat import ScaleLineTracker, process_frame, CORNERS_RATIO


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


def test_end_to_end_scale_detection():
    """Full pipeline: synthetic green mat with white vertical lines."""
    frame_h, frame_w = 1080, 1920
    frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    frame[:] = [0, 100, 0]  # green background

    mat_x_start = int(0.10 * frame_w)
    mat_x_end = int(0.90 * frame_w)
    mat_y_start = int(0.40 * frame_h)
    mat_y_end = int(0.60 * frame_h)

    # Draw white vertical lines at known cm positions
    for cm in [75, 100, 125, 150, 175, 200, 225, 250, 275]:
        warped_x = (cm - 50) / 250.0 * 1000
        x_ratio = 0.10 + (warped_x / 1000.0) * (0.90 - 0.10)
        x_pixel = int(x_ratio * frame_w)
        cv2.rectangle(frame, (x_pixel - 2, mat_y_start), (x_pixel + 2, mat_y_end), (255, 255, 255), -1)

    display, warped_display, binary, projection = process_frame(frame)

    assert warped_display.shape == (400, 1000, 3)
    assert np.sum(binary) > 0, "Binary should contain detected lines"
