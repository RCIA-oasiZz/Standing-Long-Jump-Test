import cv2
import numpy as np
import time
from scipy.signal import find_peaks
from collections import defaultdict


class MatDetector:
    """自动检测地垫边界和刻度线的主类。"""

    def __init__(self):
        self.homography_matrix = None  # 缓存透视变换矩阵
        self.scale_calibration = None  # (px_per_cm, x_zero) 缓存刻度校准
        self.frame_count = 0

    def detect_mat_boundary(self, frame):
        """自动检测地垫的四个角点。

        策略：
        1. 转灰度 + 高斯模糊去噪
        2. Canny 边缘检测
        3. 膨胀边缘使轮廓闭合
        4. 找最大四边形轮廓
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 自适应阈值处理，对光照变化更鲁棒
        edges = cv2.Canny(blurred, 30, 100)

        # 膨胀使边缘闭合
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # 找最大轮廓
        max_contour = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(max_contour) / (w * h)

        # 轮廓面积太小或太大都可能是误检
        if area_ratio < 0.05 or area_ratio > 0.95:
            return None

        # 多边形逼近
        epsilon = 0.02 * cv2.arcLength(max_contour, True)
        approx = cv2.approxPolyDP(max_contour, epsilon, True)

        # 如果逼近结果不是四边形，尝试调整 epsilon
        if len(approx) != 4:
            for factor in [0.01, 0.03, 0.04, 0.05]:
                epsilon = factor * cv2.arcLength(max_contour, True)
                approx = cv2.approxPolyDP(max_contour, epsilon, True)
                if len(approx) == 4:
                    break

        if len(approx) != 4:
            return None

        # 按顺序排列四个角：左上、右上、右下、左下
        pts = approx.reshape(4, 2).astype(np.float32)
        return self._order_points(pts)

    def _order_points(self, pts):
        """将四个点按 左上、右上、右下、左下 顺序排列。"""
        # 计算中心点
        center = np.mean(pts, axis=0)

        # 按角度排序
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        sorted_indices = np.argsort(angles)

        # 左上角角度大约是 -135度（第三象限）
        # 找到最接近 -pi 的点作为起始
        target_angle = -np.pi * 3 / 4
        best_idx = sorted_indices[0]
        best_diff = abs(angles[sorted_indices[0]] - target_angle)

        for idx in sorted_indices:
            diff = abs(angles[idx] - target_angle)
            if diff < best_diff:
                best_diff = diff
                best_idx = idx

        # 从最佳起点开始，按顺时针排列
        start_pos = list(sorted_indices).index(best_idx)
        ordered_indices = [sorted_indices[(start_pos + i) % 4] for i in range(4)]

        return pts[ordered_indices]

    def compute_homography(self, src_points, warp_w=1000, warp_h=400):
        """计算透视变换矩阵。"""
        dst_points = np.array([
            [0, 0],
            [warp_w, 0],
            [warp_w, warp_h],
            [0, warp_h]
        ], dtype=np.float32)

        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        return matrix, warp_w, warp_h

    def extract_scale_lines(self, warped, warp_h):
        """从俯视图中提取刻度线位置。

        使用多种方法融合提高鲁棒性：
        1. 形态学顶帽滤波
        2. 垂直投影
        3. 自适应峰值检测
        """
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        # 方法1：顶帽滤波提取亮线
        # 使用多个核大小，对不同宽度的线都敏感
        tophat_results = []
        for k_width in [3, 5, 7]:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_width, warp_h // 4))
            tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
            tophat_results.append(tophat)

        # 融合多个顶帽结果（取最大值）
        combined = np.maximum.reduce(tophat_results)

        # 二值化
        _, binary = cv2.threshold(combined, 30, 255, cv2.THRESH_BINARY)

        # 方法2：直接垂直投影（对刻度线这种竖线特别有效）
        # 沿垂直方向求和，每列的白色像素数
        vertical_proj = np.sum(binary, axis=0) / 255.0

        return vertical_proj, binary

    def find_peaks_robust(self, projection, min_distance=10):
        """鲁棒的峰值检测。

        使用动态阈值和多级验证。
        """
        if len(projection) == 0:
            return []

        # 动态阈值：基于信号的统计特性
        mean_val = np.mean(projection)
        std_val = np.std(projection)
        min_height = max(mean_val + std_val, 5)  # 至少5个像素响应

        # 寻峰
        peaks, properties = find_peaks(
            projection,
            height=min_height,
            distance=min_distance,
            prominence=std_val * 0.5  # 要求峰有一定突出度
        )

        # 过滤太弱的峰
        if len(peaks) > 0:
            peak_heights = projection[peaks]
            strong_mask = peak_heights > min_height
            peaks = peaks[strong_mask]

        return peaks

    def calibrate_scale(self, peaks, projection):
        """根据检测到的峰进行刻度校准。

        假设：
        - 最左边的强峰是起点线(0cm)
        - 起点线右侧第一个峰是50cm刻度线
        - 之后每条线间隔5cm

        返回 (px_per_cm, x_zero) 或 None（校准失败）
        """
        if len(peaks) < 2:
            return None

        sorted_peaks = np.sort(peaks)

        # 区分起点线和刻度线
        # 起点线通常是最左边的、响应较强的峰
        # 刻度线中，长线(10cm倍数)响应比短线强

        # 策略：找到最左边的峰作为候选起点
        # 然后找它右边响应最强的峰作为50cm
        x_zero_candidate = sorted_peaks[0]

        # 在起点右侧找50cm标记
        # 50cm是第一个刻度线，应该在起点右边一定距离
        min_gap = 20  # 最小间隔像素
        candidates = sorted_peaks[sorted_peaks > x_zero_candidate + min_gap]

        if len(candidates) == 0:
            return None

        # 取起点右边第一个峰作为50cm
        x_50_candidate = candidates[0]

        # 计算像素/厘米比率
        px_per_cm = (x_50_candidate - x_zero_candidate) / 50.0

        # 验证：检查后续峰是否符合5cm间隔规律
        expected_interval_px = 5 * px_per_cm
        valid_count = 0
        total_checks = min(5, len(candidates))

        for i in range(1, total_checks):
            expected_pos = x_50_candidate + i * expected_interval_px
            # 在期望位置附近找最近的峰
            nearby_peaks = sorted_peaks[
                (sorted_peaks > expected_pos - expected_interval_px * 0.5) &
                (sorted_peaks < expected_pos + expected_interval_px * 0.5)
            ]
            if len(nearby_peaks) > 0:
                valid_count += 1

        # 至少一半的后续峰要符合规律
        if valid_count < total_checks * 0.4:
            return None

        return px_per_cm, x_zero_candidate

    def map_peaks_to_cm(self, peaks, px_per_cm, x_zero):
        """将峰位置映射到厘米值。"""
        detections = []
        for peak_x in peaks:
            cm_value = (peak_x - x_zero) / px_per_cm
            # 四舍五入到最近的5cm
            cm_rounded = round(cm_value / 5.0) * 5
            # 过滤明显不合理的值
            if -10 <= cm_rounded <= 400:
                detections.append((int(peak_x), float(cm_rounded)))
        return detections

    def process_frame(self, frame, warp_w=1000, warp_h=400):
        """处理单帧图像，返回检测结果。"""
        self.frame_count += 1

        # 1. 检测地垫边界
        mat_corners = self.detect_mat_boundary(frame)

        # 如果检测失败，使用缓存的矩阵（如果有）
        if mat_corners is not None:
            self.homography_matrix, _, _ = self.compute_homography(mat_corners, warp_w, warp_h)
            self._current_corners = mat_corners
        elif self.homography_matrix is None:
            # 没有边界也没有缓存，无法处理
            return None

        # 2. 透视变换
        warped = cv2.warpPerspective(frame, self.homography_matrix, (warp_w, warp_h))

        # 3. 提取刻度线
        projection, binary = self.extract_scale_lines(warped, warp_h)

        # 4. 峰值检测
        peaks = self.find_peaks_robust(projection)

        # 5. 刻度校准（每10帧重新校准一次）
        if self.frame_count % 10 == 0 or self.scale_calibration is None:
            calibration = self.calibrate_scale(peaks, projection)
            if calibration is not None:
                self.scale_calibration = calibration

        # 6. 映射到厘米值
        if self.scale_calibration is not None:
            px_per_cm, x_zero = self.scale_calibration
            detections = self.map_peaks_to_cm(peaks, px_per_cm, x_zero)
        else:
            # 校准失败，返回原始峰位置
            detections = [(int(p), 0) for p in peaks]

        return {
            'warped': warped,
            'binary': binary,
            'projection': projection,
            'peaks': peaks,
            'detections': detections,
            'corners': getattr(self, '_current_corners', None),
            'matrix': self.homography_matrix
        }

    def draw_results(self, frame, result):
        """在原图上绘制检测结果。"""
        display = frame.copy()

        if result is None:
            return display

        # 画地垫边界
        if result['corners'] is not None:
            cv2.polylines(display, [result['corners'].astype(np.int32)], True, (0, 255, 255), 2)

        # 画刻度线
        inv_matrix = np.linalg.inv(result['matrix'])
        warped_h = result['warped'].shape[0]

        for peak_x, cm_value in result['detections']:
            # 在俯视图中的上下端点
            pt_top = np.array([[[peak_x, 0]]], dtype=np.float32)
            pt_bot = np.array([[[peak_x, warped_h - 1]]], dtype=np.float32)

            # 反投影到原图
            orig_top = cv2.perspectiveTransform(pt_top, inv_matrix)[0][0]
            orig_bot = cv2.perspectiveTransform(pt_bot, inv_matrix)[0][0]

            x1, y1 = int(orig_top[0]), int(orig_top[1])
            x2, y2 = int(orig_bot[0]), int(orig_bot[1])

            # 根据刻度值选择颜色
            if cm_value == 0:
                color = (0, 255, 255)  # 黄色：起点
                thickness = 3
                label = "START"
            elif cm_value % 10 == 0:
                color = (0, 0, 255)  # 红色：10cm长线
                thickness = 2
                label = f"{int(cm_value)}"
            else:
                color = (255, 0, 0)  # 蓝色：5cm短线
                thickness = 1
                label = f"{int(cm_value)}"

            cv2.line(display, (x1, y1), (x2, y2), color, thickness)

            # 标签
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.putText(display, label, (mx + 5, my), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return display


def draw_projection_debug(projection, title="Projection"):
    """投影信号调试可视化。"""
    if len(projection) == 0:
        return np.zeros((200, 100, 3), dtype=np.uint8)

    h = 200
    w = len(projection)
    img = np.zeros((h, w, 3), dtype=np.uint8)

    max_val = np.max(projection) if np.max(projection) > 0 else 1

    for x in range(w):
        bar_h = int(projection[x] / max_val * h)
        cv2.line(img, (x, h - bar_h), (x, h), (0, 255, 0), 1)

    return img


def main():
    RTSP_URL = "rtsp://admin:Abcd1234@192.168.112.251:554/cam/realmonitor?channel=1&subtype=0"

    cap = cv2.VideoCapture(RTSP_URL)
    if not cap.isOpened():
        print("无法打开RTSP流，请检查地址和网络连接")
        return

    print("RTSP流已连接，按 q 退出")

    detector = MatDetector()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取帧失败，尝试重连...")
            cap.release()
            time.sleep(1)
            cap = cv2.VideoCapture(RTSP_URL)
            continue

        # 处理帧
        result = detector.process_frame(frame)

        # 绘制结果
        display = detector.draw_results(frame, result)

        # 显示
        display_small = cv2.resize(display, None, fx=0.75, fy=0.75)

        cv2.imshow("Scale Detection", display_small)

        if result is not None:
            cv2.imshow("Bird-eye View", result['warped'])
            cv2.imshow("Binary Lines", result['binary'])
            proj_img = draw_projection_debug(result['projection'])
            cv2.imshow("Projection", proj_img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
