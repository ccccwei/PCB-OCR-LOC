"""
YOLO Keypoint 标注工具 - 芯片四角点标注

用法：
    python annotator.py <图片目录> -o <输出目录>

操作：
    - 鼠标左键：标注角点（顺序：TL → TR → BR → BL）
    - 鼠标右键：删除最近的点
    - R：重置当前图片的所有点
    - U：撤销上一个点
    - S / Enter：保存并下一张
    - A / Backspace：上一张（不保存当前修改）
    - D：删除当前图片的标注
    - Q / ESC：退出

输出格式（YOLO Keypoint）：
    <class_id> <cx> <cy> <w> <h> <x1> <y1> <v1> <x2> <y2> <v2> <x3> <y3> <v3> <x4> <y4> <v4>
    - cx, cy, w, h: 四点的外接框（归一化）
    - x1-x4, y1-y4: 四个角点坐标（归一化）
    - v1-v4: 可见性标志（2=可见）
"""

import cv2
import numpy as np
import os
import argparse
from pathlib import Path


class KeypointAnnotator:
    def __init__(self, image_dir, output_dir):
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 支持的图片格式
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        self.images = sorted([
            f for f in self.image_dir.iterdir() 
            if f.suffix.lower() in exts
        ])
        
        if not self.images:
            raise ValueError(f"目录中没有图片: {image_dir}")
        
        self.current_idx = 0
        self.points = []  # [(x, y), ...]
        self.img = None
        self.img_h = 0
        self.img_w = 0
        
        self.window_name = "YOLO Keypoint Annotator"
        self.colors = [(0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 255)]
        self.labels = ["TL", "TR", "BR", "BL"]
        
        # 找到第一张未标注的图片
        self._find_first_unlabeled()
        
    def _find_first_unlabeled(self):
        """跳到第一张未标注的图片"""
        for i, img_path in enumerate(self.images):
            label_path = self.output_dir / (img_path.stem + ".txt")
            if not label_path.exists():
                self.current_idx = i
                return
        # 全部已标注，从头开始
        self.current_idx = 0
        
    def _label_path(self, img_path):
        return self.output_dir / (img_path.stem + ".txt")
    
    def load_image(self):
        """加载当前图片和已有标注"""
        img_path = self.images[self.current_idx]
        self.img = cv2.imread(str(img_path))
        if self.img is None:
            print(f"无法加载: {img_path}")
            return False
        
        self.img_h, self.img_w = self.img.shape[:2]
        self.points = []
        
        # 加载已有标注
        label_path = self._label_path(img_path)
        if label_path.exists():
            self._load_label(label_path)
        
        return True
    
    def _load_label(self, label_path):
        """从 YOLO 格式加载标注"""
        try:
            with open(label_path, 'r') as f:
                line = f.readline().strip()
                if not line:
                    return
                parts = line.split()
                if len(parts) < 17:
                    return
                # 解析 4 个关键点
                for i in range(4):
                    x_norm = float(parts[5 + i * 3])
                    y_norm = float(parts[6 + i * 3])
                    x = int(x_norm * self.img_w)
                    y = int(y_norm * self.img_h)
                    self.points.append((x, y))
        except Exception as e:
            print(f"加载标注失败: {e}")
    
    def save_label(self):
        """保存标注为 YOLO Keypoint 格式"""
        if len(self.points) != 4:
            print(f"需要4个点才能保存，当前 {len(self.points)} 个")
            return False
        
        img_path = self.images[self.current_idx]
        label_path = self._label_path(img_path)
        
        # 计算外接框
        pts = np.array(self.points)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        
        cx = (x_min + x_max) / 2 / self.img_w
        cy = (y_min + y_max) / 2 / self.img_h
        w = (x_max - x_min) / self.img_w
        h = (y_max - y_min) / self.img_h
        
        # 构建标注行
        parts = [0, cx, cy, w, h]  # class_id + bbox
        for (x, y) in self.points:
            parts.extend([x / self.img_w, y / self.img_h, 2])  # x, y, visible
        
        line = " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in parts)
        
        with open(label_path, 'w') as f:
            f.write(line + "\n")
        
        print(f"已保存: {label_path.name}")
        return True
    
    def delete_label(self):
        """删除当前图片的标注"""
        img_path = self.images[self.current_idx]
        label_path = self._label_path(img_path)
        if label_path.exists():
            label_path.unlink()
            print(f"已删除: {label_path.name}")
        self.points = []
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 4:
                self.points.append((x, y))
                self.draw()
        elif event == cv2.EVENT_RBUTTONDOWN:
            # 删除最近的点
            if self.points:
                dists = [np.hypot(x - px, y - py) for (px, py) in self.points]
                if min(dists) < 30:
                    idx = np.argmin(dists)
                    self.points.pop(idx)
                    self.draw()
    
    def draw(self):
        display = self.img.copy()
        
        # 画点和标签
        for i, pt in enumerate(self.points):
            color = self.colors[i]
            cv2.circle(display, pt, 8, color, -1)
            cv2.circle(display, pt, 10, (255, 255, 255), 2)
            cv2.putText(display, self.labels[i], (pt[0] + 12, pt[1] + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 画连线
        if len(self.points) >= 2:
            for i in range(len(self.points) - 1):
                cv2.line(display, self.points[i], self.points[i + 1], (0, 255, 0), 2)
            if len(self.points) == 4:
                cv2.line(display, self.points[3], self.points[0], (0, 255, 0), 2)
        
        # 状态栏
        img_path = self.images[self.current_idx]
        labeled = self._label_path(img_path).exists()
        status = "✓" if labeled else "○"
        
        info = f"[{self.current_idx + 1}/{len(self.images)}] {img_path.name} {status} | Pts: {len(self.points)}/4"
        cv2.putText(display, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        help_text = "LClick=add | RClick=del | R=reset | S=save | A/D=prev/next | Q=quit"
        cv2.putText(display, help_text, (10, self.img_h - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow(self.window_name, display)
    
    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        if not self.load_image():
            print("无法加载图片")
            return
        
        # 自适应窗口
        scale = min(1400 / self.img_w, 900 / self.img_h, 1.0)
        cv2.resizeWindow(self.window_name, int(self.img_w * scale), int(self.img_h * scale))
        
        print(f"已加载 {len(self.images)} 张图片，从第 {self.current_idx + 1} 张开始")
        print("请点击窗口使其获得焦点...")
        
        self.draw()
        
        while True:
            key = cv2.waitKey(50) & 0xFF  # 50ms 更稳定
            
            if key == 27 or key == ord('q'):  # ESC / Q
                break
            
            elif key == ord('r'):  # Reset
                self.points = []
                self.draw()
            
            elif key == ord('u'):  # Undo
                if self.points:
                    self.points.pop()
                    self.draw()
            
            elif key in [ord('s'), 13]:  # Save & Next
                if self.save_label():
                    if self.current_idx < len(self.images) - 1:
                        self.current_idx += 1
                        self.load_image()
                        self.draw()
                    else:
                        print("已到最后一张")
            
            elif key in [ord('a'), 8]:  # Prev (Backspace)
                if self.current_idx > 0:
                    self.current_idx -= 1
                    self.load_image()
                    self.draw()
            
            elif key == ord('d'):  # Delete label
                self.delete_label()
                self.draw()
            
            elif key == ord('n'):  # Next without save
                if self.current_idx < len(self.images) - 1:
                    self.current_idx += 1
                    self.load_image()
                    self.draw()
        
        cv2.destroyAllWindows()
        
        # 统计
        labeled = sum(1 for img in self.images if self._label_path(img).exists())
        print(f"\n完成！已标注 {labeled}/{len(self.images)} 张")


def main():
    parser = argparse.ArgumentParser(description="YOLO Keypoint 标注工具")
    parser.add_argument("image_dir", help="图片目录")
    parser.add_argument("-o", "--output", default="labels", help="标注输出目录")
    args = parser.parse_args()
    
    annotator = KeypointAnnotator(args.image_dir, args.output)
    annotator.run()


if __name__ == "__main__":
    main()
