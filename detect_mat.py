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

# 1. 定义地垫物理边界的四个角 (左上, 右上, 右下, 左下)
# 【注意】：请根据画面重新微调这四个点。
# 假设画面左边是 50cm，右边是 300cm。
CORNERS_RATIO = np.array([
    [0.37, 0.47],  # TL 左上 (对应 50cm 处的上边缘)
    [0.81, 0.48],  # TR 右上 (对应 300cm 处的上边缘)
    [0.88, 0.60],  # BR 右下 (对应 300cm 处的下边缘)
    [0.34, 0.61],  # BL 左下 (对应 50cm 处的下边缘)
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

    # --- 2. 形态学顶帽滤波 (提取竖向白线，容忍轻微倾斜) ---
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # 宽核 (7, 30)：水平方向放宽，捕捉倾斜线条
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 30))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

    # 二值化滤除噪点
    _, binary = cv2.threshold(tophat, 40, 255, cv2.THRESH_BINARY)

    # --- 3. 倾斜感知投影 (Multi-Slope Shear Projection) ---
    # 相机偏置导致线条倾斜，且倾斜随 X 增加而增大
    # 对每个斜率逐行偏移后沿列求和，取各列最大值
    TILT_MAX = 0.15  # 最大倾斜斜率，根据实际调整（增大 = 容忍更大倾斜）
    N_SLOPES = 7     # 采样斜率数量
    slopes = np.linspace(0, TILT_MAX, N_SLOPES)
    max_proj = np.zeros(WARP_W, dtype=np.float64)

    for slope in slopes:
        sheared = np.zeros_like(binary, dtype=np.float64)
        for r in range(WARP_H):
            s = int(round(slope * r))
            if s == 0:
                sheared[r, :] = binary[r, :]
            else:
                sheared[r, :-s] = binary[r, s:]  # 左移，右端补零
        col_sum = np.sum(sheared, axis=0)
        max_proj = np.maximum(max_proj, col_sum)

    projection = max_proj

    # --- 4. 寻峰算法 (Peak Detection) ---
    min_peak_height = 255 * (WARP_H // 2)
    peaks, _ = find_peaks(projection, height=min_peak_height, distance=15)

    # --- 5. 刻度值换算与绘制 ---
    warped_display = warped.copy()
    display = frame.copy()

    cv2.polylines(display, [pts_src.astype(np.int32)], True, (0, 255, 255), 2)

    # 物理映射：最左边的线是起点(0cm)，往右第一条是50cm，之后每条+5cm
    raw_detections = []
    if len(peaks) >= 2:
        sorted_peaks = sorted(peaks)
        x_zero = sorted_peaks[0]       # 起点线（0cm）
        x_50 = sorted_peaks[1]         # 第一条刻度线（50cm）
        px_per_cm = (x_50 - x_zero) / 50.0  # 像素/厘米

        for peak_x in sorted_peaks:
            peak_val = projection[peak_x]
            is_major_line = peak_val > (255 * (WARP_H * 0.8))

            cm_value = (peak_x - x_zero) / px_per_cm
            cm_rounded = round(cm_value / 5.0) * 5

            raw_detections.append((peak_x, cm_rounded))
    elif len(peaks) == 1:
        raw_detections.append((peaks[0], 0))

    # 稳定化
    if tracker is not None:
        tracker.update(raw_detections)
        draw_detections = tracker.get_stable()
    else:
        draw_detections = raw_detections

    # --- 6. 在俯视图和原图上绘制刻度线 ---
    inv_matrix = np.linalg.inv(matrix)

    for peak_x, cm_rounded in draw_detections:
        peak_val = projection[int(peak_x)] if int(peak_x) < len(projection) else 0
        is_major_line = peak_val > (255 * (WARP_H * 0.8))
        is_zero_line = (cm_rounded == 0)

        if is_zero_line:
            color = (0, 255, 255)
            thickness = 3
            label = "START"
        elif is_major_line:
            color = (0, 0, 255)
            thickness = 2
            label = f"{int(cm_rounded)}"
        else:
            color = (255, 0, 0)
            thickness = 1
            label = f"{int(cm_rounded)}"

        # 俯视图
        cv2.line(warped_display, (int(peak_x), 0), (int(peak_x), WARP_H), color, thickness)
        text_y = 30 if is_major_line else WARP_H - 20
        cv2.putText(warped_display, label, (int(peak_x) + 5, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 反投影到原图
        pt_top = np.array([[[peak_x, 0]]], dtype=np.float32)
        pt_bot = np.array([[[peak_x, WARP_H - 1]]], dtype=np.float32)
        orig_top = cv2.perspectiveTransform(pt_top, inv_matrix)[0][0]
        orig_bot = cv2.perspectiveTransform(pt_bot, inv_matrix)[0][0]
        x1, y1 = int(orig_top[0]), int(orig_top[1])
        x2, y2 = int(orig_bot[0]), int(orig_bot[1])
        cv2.line(display, (x1, y1), (x2, y2), color, thickness)
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.putText(display, label, (mx + 5, my), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return display, warped_display, binary, projection

def draw_lines_on_original(display, warped_detections, inv_matrix, pts_src):
    """将俯视图中检测到的刻度线反投影回原图并绘制。"""
    # 画 ROI 四边形
    cv2.polylines(display, [pts_src.astype(np.int32)], True, (0, 255, 255), 2)

    for peak_x, cm_rounded in warped_detections:
        is_zero_line = (cm_rounded == 0)

        # 取俯视图中线的上下两个端点
        pt_top = np.array([[[peak_x, 0]]], dtype=np.float32)
        pt_bot = np.array([[[peak_x, 399]]], dtype=np.float32)  # WARP_H-1

        # 反投影到原图坐标
        orig_top = cv2.perspectiveTransform(pt_top, inv_matrix)[0][0]
        orig_bot = cv2.perspectiveTransform(pt_bot, inv_matrix)[0][0]

        x1, y1 = int(orig_top[0]), int(orig_top[1])
        x2, y2 = int(orig_bot[0]), int(orig_bot[1])

        if is_zero_line:
            color = (0, 255, 255)
            thickness = 3
            label = "START"
        elif cm_rounded % 10 == 0:
            color = (0, 0, 255)
            thickness = 2
            label = f"{int(cm_rounded)}"
        else:
            color = (255, 0, 0)
            thickness = 1
            label = f"{int(cm_rounded)}"

        cv2.line(display, (x1, y1), (x2, y2), color, thickness)

        # 文字画在线的中点旁边
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.putText(display, label, (mx + 5, my), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def draw_projection_debug(projection, WARP_H):
    """将投影信号可视化为一张小图，用于调试抖动来源。"""
    h, w = 200, len(projection)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    max_val = np.max(projection) if np.max(projection) > 0 else 1
    for x in range(w):
        bar_h = int(projection[x] / max_val * h)
        cv2.line(img, (x, h - bar_h), (x, h), (0, 255, 0), 1)
    return img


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

        display, warped_display, binary, projection = process_frame(frame, tracker=tracker)

        # 投影信号调试窗口（观察信号稳定性）
        proj_img = draw_projection_debug(projection, 400)

        cv2.imshow("Original + Scale Lines", display)
        cv2.imshow("Bird-eye View (Warped)", warped_display)
        cv2.imshow("Lines Extracted (Binary)", binary)
        cv2.imshow("Projection Signal", proj_img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()