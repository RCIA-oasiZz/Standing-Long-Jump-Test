import cv2
import numpy as np
import time
from scipy.signal import find_peaks
from collections import defaultdict


class ScaleLineTracker:
    """Stabilize scale line detections across multiple frames.

    Keeps a sliding window of recent detections and returns median values
    to filter out single-frame noise and outliers.
    """

    def __init__(self, window_size=10):
        self.window_size = window_size
        self.history = []  # list of scale_values lists

    def update(self, scale_values):
        """Add a new frame's detection results.

        Args:
            scale_values: List of (row, cm_value) from the detection pipeline
        """
        self.history.append(scale_values)
        if len(self.history) > self.window_size:
            self.history.pop(0)

    def get_stable(self):
        """Return stabilized scale values using median across recent frames.

        Groups lines by their cm_value (rounded to nearest 5cm) and takes
        the median row position for each group.

        Returns:
            List of (row, cm_value) with stabilized positions.
        """
        if not self.history:
            return []

        groups = defaultdict(list)
        for frame_values in self.history:
            for row, cm in frame_values:
                key = round(cm / 5) * 5
                groups[key].append(row)

        result = []
        for cm_key in sorted(groups.keys()):
            rows = groups[cm_key]
            if len(rows) >= max(2, len(self.history) // 2):
                median_row = int(np.median(rows))
                result.append((median_row, float(cm_key)))

        return result

RTSP_URL = "rtsp://admin:Abcd1234@192.168.112.251:554/cam/realmonitor?channel=1&subtype=0"

# White line detection HSV range (low saturation, high value = white)
LOWER_WHITE = np.array([0, 0, 160])
UPPER_WHITE = np.array([180, 80, 255])


def extract_white_mask(roi_img):
    """Extract white line mask from ROI image using HSV filtering + morphology."""
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_WHITE, UPPER_WHITE)

    # Morphological cleanup: close gaps in lines, remove noise
    w = roi_img.shape[1]
    k_size = max(3, w // 80)  # adaptive kernel size
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, 1))  # horizontal
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_size))   # vertical

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    return mask


def perspective_correct(img, src_corners, output_w, output_h):
    """Apply perspective transform to rectify a quadrilateral region.

    Args:
        img: Source image
        src_corners: 4 corner points ordered as [TL, TR, BR, BL]
        output_w, output_h: Output image dimensions

    Returns:
        warped: Rectified image
        M: 3x3 perspective transform matrix
    """
    dst_corners = np.array([
        [0, 0],
        [output_w - 1, 0],
        [output_w - 1, output_h - 1],
        [0, output_h - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_corners, dst_corners)
    warped = cv2.warpPerspective(img, M, (output_w, output_h))
    return warped, M


# 1. 定义地垫物理边界的四个角 (左上, 右上, 右下, 左下)
# 【注意】：请根据画面重新微调这四个点。
# 假设画面左边是 50cm，右边是 300cm。
CORNERS_RATIO = np.array([
    [0.10, 0.40],  # TL 左上 (对应 50cm 处的上边缘)
    [0.90, 0.40],  # TR 右上 (对应 300cm 处的上边缘)
    [0.90, 0.60],  # BR 右下 (对应 300cm 处的下边缘)
    [0.10, 0.60],  # BL 左下 (对应 50cm 处的下边缘)
])

def process_frame(frame, tracker=None):
    h, w = frame.shape[:2]

    # --- 1. 透视变换 (生成横向俯视图) ---
    pts_src = np.array([
        [CORNERS_RATIO[0][0] * w, CORNERS_RATIO[0][1] * h],
        [CORNERS_RATIO[1][0] * w, CORNERS_RATIO[1][1] * h],
        [CORNERS_RATIO[2][0] * w, CORNERS_RATIO[2][1] * h],
        [CORNERS_RATIO[3][0] * w, CORNERS_RATIO[3][1] * h]
    ], dtype=np.float32)

    # 设定拉平后的图像物理尺寸：宽 1000px, 高 400px (横向长方形)
    WARP_W, WARP_H = 1000, 400
    pts_dst = np.array([
        [0, 0],               # 左上 (50cm)
        [WARP_W, 0],          # 右上 (300cm)
        [WARP_W, WARP_H],     # 右下 (300cm)
        [0, WARP_H]           # 左下 (50cm)
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(frame, matrix, (WARP_W, WARP_H))

    # --- 2. 形态学顶帽滤波 (提取竖向白线) ---
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # 【修改】：构建一个竖向的矩形结构元素，宽3高30，专抓竖向线条，忽略横向干扰
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 30))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

    # 二值化滤除噪点
    _, binary = cv2.threshold(tophat, 40, 255, cv2.THRESH_BINARY)

    # --- 3. 一维积分投影 (沿 X 轴方向寻找竖线的波峰) ---
    # 【修改】：沿列求和 (axis=0)，得到长度为 WARP_W (1000) 的一维数组
    projection = np.sum(binary, axis=0)

    # --- 4. 寻峰算法 (Peak Detection) ---
    # min_peak_height: 竖线高度约为 WARP_H，假设线条至少保留了一半的长度 (比如200像素高)
    min_peak_height = 255 * (WARP_H // 2)
    peaks, _ = find_peaks(projection, height=min_peak_height, distance=15)

    # --- 5. 刻度值换算与绘制 ---
    warped_display = warped.copy()
    display = frame.copy()

    cv2.polylines(display, [pts_src.astype(np.int32)], True, (0, 255, 255), 2)

    # 物理映射逻辑：假设 X=0(最左端) 是 50cm，X=WARP_W(最右端) 是 300cm
    MIN_CM = 50
    MAX_CM = 300

    # Collect raw detections for stabilization
    raw_detections = []

    for peak_x in peaks:
        peak_val = projection[peak_x]

        # 区分长短线：长线在竖直方向跨越的像素更多
        # 如果满高是 400，长线可能接近 400*255，短线可能只有 300*255
        is_major_line = peak_val > (255 * (WARP_H * 0.8)) # 长度超过80%认为是长线

        # 线性插值计算当前 X 坐标对应的物理厘米数
        # 如果你的画面是左边300cm，右边50cm，把这里的逻辑反过来即可
        cm_value = MIN_CM + (peak_x / WARP_W) * (MAX_CM - MIN_CM)

        # 吸附到最近的 5cm 刻度
        cm_rounded = round(cm_value / 5.0) * 5

        raw_detections.append((peak_x, cm_rounded))

    # If tracker provided, update and get stabilized values
    if tracker is not None:
        tracker.update(raw_detections)
        stable = tracker.get_stable()
        draw_detections = stable
    else:
        draw_detections = raw_detections

    for peak_x, cm_rounded in draw_detections:
        peak_val = projection[peak_x] if peak_x < len(projection) else 0
        is_major_line = peak_val > (255 * (WARP_H * 0.8))

        color = (0, 0, 255) if is_major_line else (255, 0, 0)
        thickness = 2 if is_major_line else 1

        # 【修改】：绘制竖线
        cv2.line(warped_display, (peak_x, 0), (peak_x, WARP_H), color, thickness)

        # 错开长短线的文字显示位置，避免重叠
        text_y = 30 if is_major_line else WARP_H - 20
        cv2.putText(warped_display, f"{int(cm_rounded)}", (peak_x + 5, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return display, warped_display, binary

def main():
    cap = cv2.VideoCapture(RTSP_URL)
    if not cap.isOpened():
        print("无法打开RTSP流，请检查地址和网络连接")
        return

    print("RTSP流已连接，按 q 退出")

    tracker = ScaleLineTracker(window_size=10)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取帧失败，尝试重连...")
            cap.release()
            time.sleep(1)
            cap = cv2.VideoCapture(RTSP_URL)
            continue

        display, warped_display, binary = process_frame(frame, tracker=tracker)

        cv2.imshow("Original Frame with ROI", display)
        cv2.imshow("Bird-eye View (Warped)", warped_display)
        cv2.imshow("Lines Extracted (Binary)", binary)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()