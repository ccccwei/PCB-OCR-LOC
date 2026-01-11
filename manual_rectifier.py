"""
手动标注四角点的透视矫正工具

用法：
    python manual_rectifier.py input.png -o output.png

操作：
    - 鼠标左键点击标注4个角点（按顺序：左上、右上、右下、左下）
    - 按 'r' 重置所有点
    - 按 'u' 撤销上一个点
    - 按 Enter 或 'q' 确认并执行透视变换
    - 按 ESC 取消退出
"""

import cv2
import numpy as np
import argparse


class ManualRectifier:
    def __init__(self, image_path):
        self.img = cv2.imread(image_path)
        if self.img is None:
            raise ValueError(f"无法加载图片: {image_path}")
        
        self.points = []
        self.window_name = "Manual Rectifier - Click 4 corners (TL, TR, BR, BL)"
        self.colors = [(0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 255)]
        self.labels = ["TL", "TR", "BR", "BL"]
        
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((x, y))
            self.draw()
            
    def draw(self):
        display = self.img.copy()
        
        # 画已标注的点
        for i, pt in enumerate(self.points):
            color = self.colors[i]
            cv2.circle(display, pt, 8, color, -1)
            cv2.circle(display, pt, 10, (255, 255, 255), 2)
            cv2.putText(display, self.labels[i], (pt[0] + 15, pt[1] + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 画连线
        if len(self.points) >= 2:
            for i in range(len(self.points) - 1):
                cv2.line(display, self.points[i], self.points[i + 1], (0, 255, 0), 2)
            if len(self.points) == 4:
                cv2.line(display, self.points[3], self.points[0], (0, 255, 0), 2)
        
        # 提示信息
        info = f"Points: {len(self.points)}/4 | R=reset, U=undo, Enter=confirm, ESC=cancel"
        cv2.putText(display, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow(self.window_name, display)
        
    def run(self, output_path):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        # 自适应窗口大小
        h, w = self.img.shape[:2]
        scale = min(1200 / w, 800 / h, 1.0)
        cv2.resizeWindow(self.window_name, int(w * scale), int(h * scale))
        
        self.draw()
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                print("已取消")
                cv2.destroyAllWindows()
                return False
                
            elif key == ord('r'):  # Reset
                self.points = []
                self.draw()
                
            elif key == ord('u'):  # Undo
                if self.points:
                    self.points.pop()
                    self.draw()
                    
            elif key in [13, ord('q')]:  # Enter or Q
                if len(self.points) == 4:
                    break
                else:
                    print(f"需要4个点，当前只有 {len(self.points)} 个")
        
        cv2.destroyAllWindows()
        
        # 执行透视变换
        return self.warp(output_path)
    
    def warp(self, output_path):
        src = np.array(self.points, dtype=np.float32)
        
        # 计算目标尺寸
        tl, tr, br, bl = src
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
        
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            self.img, M, (dst_w, dst_h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )
        
        cv2.imwrite(output_path, warped)
        print(f"已保存: {output_path} ({dst_w}x{dst_h})")
        return True


def main():
    parser = argparse.ArgumentParser(description="手动标注四角点透视矫正")
    parser.add_argument("input", help="输入图片路径")
    parser.add_argument("-o", "--output", default="rectified_manual.png", help="输出图片路径")
    args = parser.parse_args()
    
    rectifier = ManualRectifier(args.input)
    rectifier.run(args.output)


if __name__ == "__main__":
    main()
