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
        self._click_points = []  # 手动标定点
        self._calibrated = False
        self._peaks_history = []  # 峰值历史，用于稳定
        self._stable_peaks = None  # 稳定后的峰值

        # 预设标定点（缩放0.5后的坐标，需要乘2还原）
        scale = 0.5
        preset_points = [
            [487, 349],  # 左上
            [1014, 343], # 右上
            [1092, 425], # 右下
            [452, 441]   # 左下
        ]
        # 还原到原图尺寸
        pts = np.array(preset_points, dtype=np.float32) / scale
        pts = self._order_points(pts)
        self.homography_matrix, _, _ = self.compute_homography(pts, 1000, 400)
        self._current_corners = pts
        self._calibrated = True

    def _mouse_callback(self, event, x, y, flags, param):
        """鼠标回调：点击4个角点进行标定。"""
        if event == cv2.EVENT_LBUTTONDOWN and len(self._click_points) < 4:
            self._click_points.append([x, y])
            print(f"点击了第 {len(self._click_points)} 个点: ({x}, {y})")

    def manual_calibrate(self, frame, warp_w=1000, warp_h=400):
        """手动标定：让用户点击4个角点。顺序：左上、右上、右下、左下。"""
        self._click_points = []
        window_name = "CALIBRATION: Click 4 corners, then SPACE"
        scale = 0.5
        small_frame = cv2.resize(frame, None, fx=scale, fy=scale)

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self._mouse_callback)

        print("=" * 50)
        print("手动标定模式")
        print("请按顺序点击4个角点：")
        print("  1. 左上角")
        print("  2. 右上角")
        print("  3. 右下角")
        print("  4. 左下角")
        print("点击完4个点后，按空格键确认")
        print("按 ESC 取消")
        print("=" * 50)

        while True:
            display = small_frame.copy()

            # 画已点击的点（坐标已经是缩放后的）
            for i, pt in enumerate(self._click_points):
                cv2.circle(display, tuple(pt), 5, (0, 0, 255), -1)
                cv2.putText(display, str(i + 1), (pt[0] + 10, pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # 画连线
            if len(self._click_points) >= 2:
                for i in range(len(self._click_points) - 1):
                    cv2.line(display, tuple(self._click_points[i]),
                             tuple(self._click_points[i + 1]), (0, 255, 0), 2)
                if len(self._click_points) == 4:
                    cv2.line(display, tuple(self._click_points[3]),
                             tuple(self._click_points[0]), (0, 255, 0), 2)

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                cv2.destroyWindow(window_name)
                return False
            elif key == 32 and len(self._click_points) == 4:  # SPACE
                break

        cv2.destroyWindow(window_name)

        # 把缩放后的坐标还原回原图尺寸
        pts = np.array(self._click_points, dtype=np.float32) / scale
        pts = self._order_points(pts)

        # 计算透视变换矩阵
        self.homography_matrix, _, _ = self.compute_homography(pts, warp_w, warp_h)
        self._current_corners = pts
        self._calibrated = True

        print("标定完成！")
        return True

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
        """从俯视图中提取刻度线位置。"""
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        # 顶帽滤波提取亮线 - 只用一个核，够用了
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, warp_h // 4))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

        # 二值化
        _, binary = cv2.threshold(tophat, 30, 255, cv2.THRESH_BINARY)

        # 垂直投影
        vertical_proj = np.sum(binary, axis=0) / 255.0

        return vertical_proj, binary

    def find_peaks_robust(self, projection, binary, min_distance=10):
        """鲁棒的峰值检测。

        使用动态阈值和多级验证。
        """
        if len(projection) == 0:
            return []

        # 动态阈值：基于信号的统计特性
        mean_val = np.mean(projection)
        std_val = np.std(projection)
        min_height = max(mean_val * 0.5, 3)

        # 寻峰
        peaks, properties = find_peaks(
            projection,
            height=min_height,
            distance=min_distance,
            prominence=std_val * 0.2
        )

        # 过滤边缘（边框竖线在边缘）
        edge_margin = 50
        w = len(projection)
        peaks = peaks[(peaks > edge_margin) & (peaks < w - edge_margin)]

        # 验证：检查每个峰是否是真正的竖直线（从上到下贯穿）
        verified_peaks = []
        h = binary.shape[0]
        for px in peaks:
            # 检查该列的白色像素分布
            col = binary[:, int(px)]
            white_pixels = np.sum(col > 0)

            # 竖直线应该有较高的白色像素占比（至少30%的高度）
            if white_pixels > h * 0.3:
                # 检查白色像素的连续性：计算最大连续段
                max_consecutive = 0
                current = 0
                for v in col:
                    if v > 0:
                        current += 1
                        max_consecutive = max(max_consecutive, current)
                    else:
                        current = 0

                # 最大连续段至少占高度的20%
                if max_consecutive > h * 0.2:
                    verified_peaks.append(px)

        return np.array(verified_peaks)

    def calibrate_scale(self, peaks, projection):
        """根据检测到的峰进行刻度校准。

        假设：
        - 最左边的峰是起点线(0cm)
        - 之后的峰按间距推算刻度值

        返回 (px_per_cm, x_zero) 或 None（校准失败）
        """
        if len(peaks) < 2:
            return None

        sorted_peaks = np.sort(peaks)

        # 最左边的峰作为起点(0cm)
        x_zero = sorted_peaks[0]

        # 计算相邻峰的间距，取中位数作为5cm的像素距离
        intervals = np.diff(sorted_peaks)
        if len(intervals) == 0:
            return None

        # 过滤异常间距（太大或太小的）
        median_interval = np.median(intervals)
        valid_intervals = intervals[
            (intervals > median_interval * 0.5) &
            (intervals < median_interval * 2)
        ]

        if len(valid_intervals) == 0:
            valid_intervals = intervals

        avg_interval = np.mean(valid_intervals)
        px_per_cm = avg_interval / 5.0  # 每5cm一个刻度

        # 验证：检查间距是否相对一致
        if px_per_cm < 1:  # 太小不合理
            return None

        return px_per_cm, x_zero

    def stabilize_peaks(self, peaks, window_size=5):
        """稳定峰值检测结果，减少帧间抖动。"""
        if len(peaks) == 0:
            return peaks

        self._peaks_history.append(peaks.copy())
        if len(self._peaks_history) > window_size:
            self._peaks_history.pop(0)

        # 如果历史不够，直接返回当前结果
        if len(self._peaks_history) < 3:
            return peaks

        # 对每个历史帧的峰值进行聚类
        try:
            all_peaks = np.concatenate(self._peaks_history)
        except:
            return peaks

        if len(all_peaks) == 0:
            return peaks

        # 按位置排序，相近的峰合并
        sorted_peaks = np.sort(all_peaks)
        merged = [sorted_peaks[0]]
        merge_distance = 10  # 10像素内的峰认为是同一个

        for p in sorted_peaks[1:]:
            if p - merged[-1] > merge_distance:
                merged.append(p)
            else:
                # 合并：取平均值
                merged[-1] = (merged[-1] + p) / 2

        return np.array(merged)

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

        # 使用预设的透视变换矩阵（已在 __init__ 中设置）
        if self.homography_matrix is None:
            return {
                'warped': np.zeros((warp_h, warp_w, 3), dtype=np.uint8),
                'binary': np.zeros((warp_h, warp_w), dtype=np.uint8),
                'projection': np.zeros(warp_w),
                'peaks': np.array([]),
                'detections': [],
                'corners': None,
                'matrix': None,
                'boundary_found': False
            }

        # 1. 透视变换
        warped = cv2.warpPerspective(frame, self.homography_matrix, (warp_w, warp_h))

        # 2. 提取刻度线
        projection, binary = self.extract_scale_lines(warped, warp_h)

        # 3. 峰值检测
        peaks = self.find_peaks_robust(projection, binary)

        # 4. 刻度校准（只校准一次，之后缓存）
        if self.scale_calibration is None:
            calibration = self.calibrate_scale(peaks, projection)
            if calibration is not None:
                self.scale_calibration = calibration

        # 5. 映射到厘米值
        if self.scale_calibration is not None:
            px_per_cm, x_zero = self.scale_calibration
            detections = self.map_peaks_to_cm(peaks, px_per_cm, x_zero)
        else:
            detections = [(int(p), 0) for p in peaks]

        return {
            'warped': warped,
            'binary': binary,
            'projection': projection,
            'peaks': peaks,
            'detections': detections,
            'corners': getattr(self, '_current_corners', None),
            'matrix': self.homography_matrix,
            'boundary_found': True,
            'warp_h': warp_h
        }

    def draw_results(self, frame, result):
        """在原图上绘制检测结果，始终显示调试状态。"""
        display = frame.copy()

        # 画地垫边界
        if result['corners'] is not None:
            cv2.polylines(display, [result['corners'].astype(np.int32)], True, (0, 255, 255), 2)

        # 画刻度线
        if result['matrix'] is not None:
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

        # 状态信息 - 始终显示
        status_lines = []
        if not result['boundary_found']:
            status_lines.append("BOUNDARY: NOT FOUND")
        else:
            status_lines.append("BOUNDARY: OK")

        if len(result['peaks']) == 0:
            status_lines.append("PEAKS: 0")
        else:
            status_lines.append(f"PEAKS: {len(result['peaks'])}")

        if len(result['detections']) == 0:
            status_lines.append("DETECTIONS: 0")
        else:
            status_lines.append(f"DETECTIONS: {len(result['detections'])}")

        if self.scale_calibration is None:
            status_lines.append("CALIBRATION: FAILED")
        else:
            status_lines.append("CALIBRATION: OK")

        # 画状态信息
        y_offset = 30
        for line in status_lines:
            cv2.putText(display, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 30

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


def draw_warped_with_lines(warped, detections, warp_h):
    """在俯视图上画检测到的刻度线，方便核对。"""
    display = warped.copy()

    for peak_x, cm_value in detections:
        peak_x = int(peak_x)

        # 根据刻度值选择颜色和位置
        if cm_value == 0:
            color = (0, 255, 255)  # 黄色：起点
            thickness = 3
            label = "START"
            text_y = 30  # 上方
        elif cm_value % 10 == 0:
            color = (0, 0, 255)  # 红色：10cm长线
            thickness = 2
            label = f"{int(cm_value)}"
            text_y = 30  # 上方
        else:
            color = (255, 0, 0)  # 蓝色：5cm短线
            thickness = 1
            label = f"{int(cm_value)}"
            text_y = warp_h - 20  # 下方

        # 画竖线
        cv2.line(display, (peak_x, 0), (peak_x, warp_h - 1), color, thickness)

        # 画标签
        cv2.putText(display, label, (peak_x + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return display


def main():
    RTSP_URL = "rtsp://admin:Abcd1234@192.168.112.251:554/cam/realmonitor?channel=1&subtype=0"

    cap = cv2.VideoCapture(RTSP_URL)
    if not cap.isOpened():
        print("无法打开RTSP流，请检查地址和网络连接")
        return

    print("RTSP流已连接")
    print("按 q 退出，按 c 进入手动标定")

    detector = MatDetector()

    # 先读一帧用于标定
    ret, first_frame = cap.read()
    if not ret:
        print("无法读取帧")
        return

    # 自动尝试边界检测，失败则提示手动标定
    result = detector.process_frame(first_frame)
    if not result['boundary_found']:
        print("自动边界检测失败，请手动标定（按 c）")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取帧失败，尝试重连...")
            cap.release()
            time.sleep(1)
            cap = cv2.VideoCapture(RTSP_URL)
            continue

        # 处理帧 - 永远返回结果，不会是 None
        result = detector.process_frame(frame)

        # 绘制结果 - 始终显示状态信息
        display = detector.draw_results(frame, result)

        # 从原图截取地垫区域（用标定点的外接矩形）
        if result['corners'] is not None:
            pts = result['corners'].astype(np.int32)
            x_min = max(0, np.min(pts[:, 0]) - 20)
            x_max = min(frame.shape[1], np.max(pts[:, 0]) + 20)
            y_min = max(0, np.min(pts[:, 1]) - 20)
            y_max = min(frame.shape[0], np.max(pts[:, 1]) + 20)

            # 截取并放大
            mat_crop = frame[y_min:y_max, x_min:x_max]
            crop_h, crop_w = mat_crop.shape[:2]
            zoom_scale = min(800 / crop_w, 600 / crop_h, 2.0)  # 最大放大2倍
            mat_zoom = cv2.resize(mat_crop, None, fx=zoom_scale, fy=zoom_scale)

            # 在截取图上画刻度线（偏移坐标）
            offset_x = int(x_min * zoom_scale)
            offset_y = int(y_min * zoom_scale)
            for peak_x, cm_value in result['detections']:
                # 反投影到原图坐标
                pt_top = np.array([[[peak_x, 0]]], dtype=np.float32)
                pt_bot = np.array([[[peak_x, result['warp_h'] - 1]]], dtype=np.float32)
                inv_matrix = np.linalg.inv(result['matrix'])
                orig_top = cv2.perspectiveTransform(pt_top, inv_matrix)[0][0]
                orig_bot = cv2.perspectiveTransform(pt_bot, inv_matrix)[0][0]

                x1 = int(orig_top[0] * zoom_scale) - offset_x
                y1 = int(orig_top[1] * zoom_scale) - offset_y
                x2 = int(orig_bot[0] * zoom_scale) - offset_x
                y2 = int(orig_bot[1] * zoom_scale) - offset_y

                if cm_value == 0:
                    color = (0, 255, 255)
                    thickness = 3
                    label = "START"
                elif cm_value % 10 == 0:
                    color = (0, 0, 255)
                    thickness = 2
                    label = f"{int(cm_value)}"
                else:
                    color = (255, 0, 0)
                    thickness = 1
                    label = f"{int(cm_value)}"

                cv2.line(mat_zoom, (x1, y1), (x2, y2), color, thickness)

                # 标签：红色在上面，蓝色在下面
                if cm_value % 10 == 0 or cm_value == 0:
                    text_y = y1 + 20  # 上方
                else:
                    text_y = y2 - 10  # 下方

                cv2.putText(mat_zoom, label, (x2 + 5, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.imshow("Mat Zoom (check lines)", mat_zoom)

        # 其他调试窗口
        scale = 0.5
        display_small = cv2.resize(display, None, fx=scale, fy=scale)
        binary_small = cv2.resize(cv2.cvtColor(result['binary'], cv2.COLOR_GRAY2BGR), None, fx=scale, fy=scale)
        proj_img = draw_projection_debug(result['projection'])
        proj_small = cv2.resize(proj_img, None, fx=scale, fy=scale)

        cv2.imshow("Scale Detection", display_small)
        cv2.imshow("Binary Lines", binary_small)
        cv2.imshow("Projection", proj_small)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # 手动标定
            detector.manual_calibrate(frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
