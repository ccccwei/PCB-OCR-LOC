"""
基于芯片轮廓的全局透视矫正器

原理：
1. 使用 PaddleOCR 检测文字框，过滤掉纸上的文字，只保留芯片上的
2. 用 KMeans 分割芯片顶面（区分黑塑料/灰金属/白背景）
3. 用距离变换去掉引脚齿状凸起
4. 用芯片轮廓的四角做透视变换
"""

import cv2
import numpy as np


class GlobalRectifier:
    def __init__(self, debug=False):
        self.debug = debug
        self.detector = None

    def _init_detector(self):
        """延迟初始化检测器"""
        if self.detector is None:
            from paddleocr import TextDetection
            self.detector = TextDetection(device="cpu")

    def detect_boxes(self, image_path):
        """使用 PaddleOCR 检测文字框"""
        self._init_detector()
        result = self.detector.predict(image_path)

        boxes = []
        for res in result:
            if "dt_polys" in res:
                for poly in res["dt_polys"]:
                    boxes.append(np.array(poly, dtype=np.float32))
        return boxes

    def order_quad(self, pts):
        """稳定的四边形排序：按角度排序，再旋转到 tl 开头"""
        c = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        pts = pts[np.argsort(ang)]  # CCW
        s = pts.sum(axis=1)
        i = np.argmin(s)  # tl = min(x+y)
        return np.roll(pts, -i, axis=0).astype(np.float32)

    def detect_chip_quad(self, roi_bgr):
        """
        在 ROI 内检测芯片顶面的四边形轮廓
        使用 KMeans 分割 + 距离变换去齿
        """
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        v_blur = cv2.GaussianBlur(v, (5, 5), 0)

        # --- 1) KMeans 聚类 3 类：背景(亮) / 金属(中) / 塑料(暗) ---
        vals = v_blur.reshape(-1, 1).astype(np.float32)
        N = vals.shape[0]
        sample_n = min(50000, N)
        idx = np.random.choice(N, sample_n, replace=False)
        samples = vals[idx]

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
        K = 3
        _, _, centers = cv2.kmeans(samples, K, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        centers = centers.flatten()

        dark_idx = int(np.argmin(centers))
        # 把每个像素分到最近的 center
        dists = np.abs(vals - centers.reshape(1, -1))  # (N, K)
        labels_full = np.argmin(dists, axis=1).reshape(v_blur.shape)
        mask = (labels_full == dark_idx).astype(np.uint8) * 255

        # --- 2) 形态学处理 ---
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)

        if self.debug:
            cv2.imwrite("dbg_chip_mask.png", mask)

        # --- 3) 距离变换去掉引脚齿状凸起 ---
        binmask = (mask > 0).astype(np.uint8)
        dt = cv2.distanceTransform(binmask * 255, cv2.DIST_L2, 5)

        # 阈值取最短边的 2%
        t = max(6, int(min(mask.shape[:2]) * 0.02))
        core = (dt > t).astype(np.uint8) * 255

        # 平滑 core
        core = cv2.morphologyEx(
            core,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
            iterations=1
        )

        if self.debug:
            cv2.imwrite("dbg_chip_core.png", core)

        # --- 4) 找轮廓 ---
        cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None

        # 选最大轮廓
        cnt = max(cnts, key=cv2.contourArea)

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4:
            quad = approx.reshape(-1, 2).astype(np.float32)
        else:
            rect = cv2.minAreaRect(cnt)
            quad = cv2.boxPoints(rect).astype(np.float32)

        quad = self.order_quad(quad)
        return quad

    def filter_boxes_on_chip(self, boxes, img):
        """过滤 OCR 框：只保留落在暗区域(芯片)上的文字框"""
        H, W = img.shape[:2]
        hsv_full = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v_full = hsv_full[:, :, 2]

        filtered = []
        for b in boxes:
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [b.astype(np.int32)], 255)
            mean_v = float(v_full[m > 0].mean()) if np.any(m > 0) else 255.0
            if mean_v < 140:  # 只保留暗区域的框
                filtered.append(b)

        return filtered

    def rectify(self, image_path, output_path, roi_pad_ratio=0.5):
        """主函数：OCR定位ROI -> 分割芯片 -> 透视矫正"""
        img = cv2.imread(image_path)
        if img is None:
            print(f"Failed to load {image_path}")
            return False

        H, W = img.shape[:2]

        # 1) 用 OCR boxes 定位 ROI
        print("Detecting text boxes for ROI...")
        boxes = self.detect_boxes(image_path)
        print(f"Found {len(boxes)} text boxes")

        # 过滤掉纸上的文字框（如 0cm/1cm/2cm）
        boxes = self.filter_boxes_on_chip(boxes, img)
        print(f"Filtered text boxes on chip: {len(boxes)}")

        if self.debug and boxes:
            debug_img = img.copy()
            for box in boxes:
                pts = box.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(debug_img, [pts], True, (0, 255, 0), 2)
            cv2.imwrite("dbg_detected_boxes.png", debug_img)

        # 计算 ROI
        if boxes and len(boxes) > 0:
            pts = np.vstack(boxes).astype(np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            pad = int(max(w, h) * roi_pad_ratio)
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(W, x + w + pad)
            y1 = min(H, y + h + pad)
        else:
            # 没有检测到文字，用全图
            x0, y0, x1, y1 = 0, 0, W, H

        roi = img[y0:y1, x0:x1].copy()

        if self.debug:
            cv2.imwrite("dbg_roi.png", roi)

        # 2) 在 ROI 内找芯片四角
        print("Detecting chip quadrilateral...")
        quad_roi = self.detect_chip_quad(roi)

        if quad_roi is None:
            print("Failed to detect chip contour")
            return False

        # 转换回原图坐标
        quad = quad_roi + np.array([x0, y0], dtype=np.float32)

        if self.debug:
            debug_img2 = img.copy()
            pts = quad.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(debug_img2, [pts], True, (0, 0, 255), 3)
            cv2.imwrite("dbg_chip_quad.png", debug_img2)

        # 3) 计算目标尺寸
        tl, tr, br, bl = quad
        w1 = np.linalg.norm(tr - tl)
        w2 = np.linalg.norm(br - bl)
        h1 = np.linalg.norm(bl - tl)
        h2 = np.linalg.norm(br - tr)
        dst_w = int(np.ceil(max(w1, w2)))
        dst_h = int(np.ceil(max(h1, h2)))

        dst = np.array([
            [0, 0],
            [dst_w - 1, 0],
            [dst_w - 1, dst_h - 1],
            [0, dst_h - 1]
        ], dtype=np.float32)

        # 4) 透视变换
        M = cv2.getPerspectiveTransform(quad, dst)
        warped = cv2.warpPerspective(
            img, M, (dst_w, dst_h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )

        print(f"Output size: {dst_w}x{dst_h}")
        cv2.imwrite(output_path, warped)
        print(f"Saved: {output_path}")
        return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Chip perspective rectification")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("-o", "--output", default="rectified.png", help="Output image path")
    parser.add_argument("--debug", action="store_true", help="Save debug images")
    parser.add_argument("--roi-pad", type=float, default=0.5, help="ROI padding ratio")
    args = parser.parse_args()

    rectifier = GlobalRectifier(debug=args.debug)
    rectifier.rectify(args.input, args.output, roi_pad_ratio=args.roi_pad)


if __name__ == "__main__":
    main()
