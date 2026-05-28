import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detect_mat import ScaleLineTracker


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
