#!/usr/bin/env python3
"""
sort_vision.py — 物品识别模块

功能：
  1. 从 G2 头部彩色相机 + 深度相机获取图像
  2. 识别桌面上所有物品的颜色和 3D 位置
  3. 返回物品列表：[{"color": "red", "pos_base": [x,y,z], "bbox": ...}, ...]

依赖：opencv-python, numpy, agibot_gdk

设计原则：
  - 完全对齐 g2_fetch_bottle.py 的图像解码逻辑（同一套 _decode_image）
  - 支持多物品同时检测（返回列表，不只是最大轮廓）
  - 按距离从近到远排序，机器人逐一处理
"""

import math
import time
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("⚠️  未找到 opencv-python，视觉功能不可用")
    print("    pip install opencv-python")

try:
    import agibot_gdk
except ImportError:
    agibot_gdk = None

from sort_config import (
    COLOR_RANGES, MIN_CONTOUR_AREA, ITEM_TO_BIN
)


# ════════════════════════════════════════════════════════════
#  图像解码（完全对齐 g2_fetch_bottle.py）
# ════════════════════════════════════════════════════════════

def decode_bgr(image) -> Optional[np.ndarray]:
    """
    GDK Image → OpenCV BGR ndarray (H,W,3) uint8
    对齐: g2_fetch_bottle.py BottleDetector._decode_image()
    """
    if image is None:
        return None
    if not hasattr(image, 'data') or image.data is None:
        return None
    if len(image.data) == 0:
        return None
    if not HAS_CV2:
        return None

    try:
        enc = image.encoding
        if enc == agibot_gdk.Encoding.JPEG or enc == agibot_gdk.Encoding.PNG:
            arr = np.frombuffer(image.data, np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)  # → BGR

        elif enc == agibot_gdk.Encoding.UNCOMPRESSED:
            cf = image.color_format
            if cf == agibot_gdk.ColorFormat.RGB:
                arr = np.frombuffer(image.data, dtype=np.uint8)
                arr = arr.reshape((image.height, image.width, 3))
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif cf == agibot_gdk.ColorFormat.BGR:
                arr = np.frombuffer(image.data, dtype=np.uint8)
                return arr.reshape((image.height, image.width, 3))
            elif cf == agibot_gdk.ColorFormat.GRAY8:
                arr = np.frombuffer(image.data, dtype=np.uint8)
                arr = arr.reshape((image.height, image.width))
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    except Exception as e:
        print(f"[Vision] 图像解码失败: {e}")
    return None


def decode_depth_meters(image) -> Optional[np.ndarray]:
    """
    GDK 深度 Image → float32 ndarray (H,W)，单位：米
    对齐: g2_fetch_bottle.py BottleDetector._decode_depth()
    """
    if image is None or not hasattr(image, 'data') or len(image.data) == 0:
        return None
    try:
        enc = image.encoding
        cf  = image.color_format if hasattr(image, 'color_format') else None
        if enc == agibot_gdk.Encoding.UNCOMPRESSED:
            if cf in (agibot_gdk.ColorFormat.GRAY16,
                      agibot_gdk.ColorFormat.RS2_FORMAT_Z16):
                arr = np.frombuffer(image.data, dtype=np.uint16)
                arr = arr.reshape((image.height, image.width))
                return arr.astype(np.float32) / 1000.0   # mm → m
        # 兜底：尝试通用解码
        if HAS_CV2:
            nparr   = np.frombuffer(image.data, np.uint8)
            decoded = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            if decoded is not None and decoded.dtype == np.uint16:
                return decoded.astype(np.float32) / 1000.0
    except Exception as e:
        print(f"[Vision] 深度图解码失败: {e}")
    return None


# ════════════════════════════════════════════════════════════
#  颜色检测
# ════════════════════════════════════════════════════════════

def detect_color_objects(bgr: np.ndarray) -> List[Dict]:
    """
    在 BGR 图像中检测所有颜色物品。
    返回列表，每项：
      {"color": str, "cx": int, "cy": int, "area": float, "bbox": (x,y,w,h)}
    面积从大到小排序。
    """
    if not HAS_CV2 or bgr is None:
        return []

    # 轻微模糊，减少噪声
    blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
    hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    results = []

    for color_name, ranges in COLOR_RANGES.items():
        # 合并多段 mask（红色需要两段）
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for r in ranges:
            lo = np.array(r["lower"], dtype=np.uint8)
            hi = np.array(r["upper"], dtype=np.uint8)
            mask |= cv2.inRange(hsv, lo, hi)

        # 形态学处理
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

        # 找轮廓
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_CONTOUR_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cx = x + w // 2
            cy = y + h // 2
            results.append({
                "color": color_name,
                "cx":    cx,
                "cy":    cy,
                "area":  area,
                "bbox":  (x, y, w, h),
            })

    # 面积从大到小排序（最大的物品最先被处理）
    results.sort(key=lambda d: d["area"], reverse=True)
    return results


# ════════════════════════════════════════════════════════════
#  3D 坐标计算
# ════════════════════════════════════════════════════════════

def pixel_to_3d(px: int, py: int, depth_m: float,
                intrinsic: Dict) -> List[float]:
    """
    像素坐标 + 深度 → 相机坐标系 3D 点 [X, Y, Z]
    针孔模型：X=(px-cx)*Z/fx, Y=(py-cy)*Z/fy, Z=depth
    对齐: g2_fetch_bottle.py BottleDetector.pixel_to_3d()
    """
    fx = intrinsic.get("fx", 600.0)
    fy = intrinsic.get("fy", 600.0)
    cx = intrinsic.get("cx", 320.0)
    cy = intrinsic.get("cy", 240.0)
    X  = (px - cx) * depth_m / fx
    Y  = (py - cy) * depth_m / fy
    return [X, Y, depth_m]


def camera_to_base_link(cam_3d: List[float], tf) -> Optional[List[float]]:
    """
    相机坐标系 → base_link 坐标系
    对齐: g2_fetch_bottle.py camera_to_base_link()
    tf: agibot_gdk.TF 对象
    """
    if tf is None:
        return None
    try:
        # 使用 TF 模块做坐标变换（头部彩色相机到 base_link）
        # get_tf_from_base_link 返回 base_link → frame 的变换
        # 此处需要 frame → base_link，即取逆
        t = tf.get_tf_from_base_link("head_color_optical_frame")
        # 提取旋转矩阵（四元数 → 3x3）
        qx, qy, qz, qw = t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w
        # 四元数 → 旋转矩阵（base_link → cam）
        R = np.array([
            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
            [2*(qx*qy+qw*qz),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
            [2*(qx*qz-qw*qy),   2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)],
        ])
        p = np.array([t.translation.x, t.translation.y, t.translation.z])
        # cam → base_link：base_pt = R^T * (cam_pt - p)
        cam_pt  = np.array(cam_3d)
        base_pt = R.T @ (cam_pt - p)
        return base_pt.tolist()
    except Exception as e:
        print(f"[Vision] TF 变换失败: {e}")
        # 降级：直接返回相机坐标（仅在 TF 不可用时）
        print("[Vision] ⚠️  使用近似坐标（无 TF 校正），位置可能偏差 5-10cm")
        # G2 头部相机大约在 base_link 前方 0.3m、上方 1.3m
        approx = [cam_3d[2] + 0.3, -cam_3d[0], 1.3 - cam_3d[1]]
        return approx


# ════════════════════════════════════════════════════════════
#  主检测器类
# ════════════════════════════════════════════════════════════

class ObjectDetector:
    """
    桌面物品检测器
    每次 detect_all() 返回桌面上所有物品的颜色 + 3D 位置列表
    """

    def __init__(self, camera, tf=None):
        """
        camera: agibot_gdk.Camera 对象
        tf:     agibot_gdk.TF 对象（可选，用于精确坐标变换）
        """
        self.camera = camera
        self.tf     = tf

        # 获取相机内参（对齐 g2_fetch_bottle.py）
        self._intrinsic = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0}
        try:
            intr = self.camera.get_camera_intrinsic(agibot_gdk.CameraType.kHeadColor)
            self._intrinsic = {
                "fx": intr.intrinsic[0],
                "fy": intr.intrinsic[1],
                "cx": intr.intrinsic[2],
                "cy": intr.intrinsic[3],
            }
            print(f"[Vision] 相机内参: fx={self._intrinsic['fx']:.1f} "
                  f"fy={self._intrinsic['fy']:.1f} "
                  f"cx={self._intrinsic['cx']:.1f} "
                  f"cy={self._intrinsic['cy']:.1f}")
        except Exception as e:
            print(f"[Vision] ⚠️  无法获取相机内参，使用默认值: {e}")

    def _get_depth_at(self, cx: int, cy: int,
                      color_w: int, color_h: int,
                      radius: int = 6) -> float:
        """
        在 (cx, cy) 附近取深度中值，鲁棒于噪声
        对齐: g2_fetch_bottle.py detect() 深度提取逻辑
        """
        default_depth = 0.5   # 无深度时默认 50cm

        try:
            depth_raw = self.camera.get_latest_image(
                agibot_gdk.CameraType.kHeadDepth, 300.0
            )
            depth_arr = decode_depth_meters(depth_raw)
            if depth_arr is None:
                return default_depth

            h_d, w_d = depth_arr.shape
            # 将彩色图坐标映射到深度图坐标
            dx = int(cx * w_d / color_w)
            dy = int(cy * h_d / color_h)
            y0, y1 = max(0, dy - radius), min(h_d, dy + radius)
            x0, x1 = max(0, dx - radius), min(w_d, dx + radius)
            patch = depth_arr[y0:y1, x0:x1]
            valid = patch[(patch > 0.05) & (patch < 3.0)]  # 5cm~3m
            if len(valid) > 0:
                return float(np.median(valid))
        except Exception as e:
            print(f"[Vision] 获取深度失败: {e}")

        return default_depth

    def detect_all(self,
                   max_objects: int = 5,
                   retries: int = 3) -> List[Dict[str, Any]]:
        """
        检测桌面所有物品，返回列表（按距离从近到远）。
        每项格式：
          {
            "color":    str,              # "red" / "blue" / "green" / "yellow"
            "bin":      str,              # "left" / "right"
            "prompt":   str,              # π0 语言指令
            "pos_base": [x, y, z],        # base_link 坐标（米）
            "pixel":    (cx, cy),         # 图像像素坐标
            "depth_m":  float,            # 深度（米）
            "area":     float,            # 轮廓面积（像素²）
          }
        """
        for attempt in range(retries):
            # 1. 取彩色图
            try:
                color_raw = self.camera.get_latest_image(
                    agibot_gdk.CameraType.kHeadColor, 1000.0
                )
                bgr = decode_bgr(color_raw)
            except Exception as e:
                print(f"[Vision] 取图失败 (尝试 {attempt+1}/{retries}): {e}")
                time.sleep(0.3)
                continue

            if bgr is None:
                print(f"[Vision] 图像解码失败 (尝试 {attempt+1}/{retries})")
                time.sleep(0.3)
                continue

            H, W = bgr.shape[:2]

            # 2. 颜色检测，找所有物品
            raw_objs = detect_color_objects(bgr)
            if not raw_objs:
                print(f"[Vision] 未检测到物品 (尝试 {attempt+1}/{retries})")
                time.sleep(0.5)
                continue

            # 3. 为每个物品获取深度 + 3D 坐标
            results = []
            for obj in raw_objs[:max_objects]:
                cx, cy = obj["cx"], obj["cy"]
                depth  = self._get_depth_at(cx, cy, W, H)
                cam_3d = pixel_to_3d(cx, cy, depth, self._intrinsic)
                base_3d = camera_to_base_link(cam_3d, self.tf) or cam_3d

                color  = obj["color"]
                bin_id = ITEM_TO_BIN.get(color, "right")

                from sort_config import LANG_TEMPLATES
                prompt = LANG_TEMPLATES.get(color, LANG_TEMPLATES["unknown"])

                results.append({
                    "color":    color,
                    "bin":      bin_id,
                    "prompt":   prompt,
                    "pos_base": base_3d,
                    "pixel":    (cx, cy),
                    "depth_m":  depth,
                    "area":     obj["area"],
                })
                print(f"[Vision] ✅ {color:8s} 像素=({cx},{cy})  "
                      f"深度={depth:.2f}m  "
                      f"base=({base_3d[0]:.2f},{base_3d[1]:.2f},{base_3d[2]:.2f})")

            # 按深度（由近及远）排序
            results.sort(key=lambda d: d["depth_m"])
            return results

        print("[Vision] ❌ 多次尝试后仍未检测到物品")
        return []

    def save_debug_image(self, bgr: np.ndarray,
                         objects: List[Dict],
                         path: str = "debug_detection.jpg"):
        """保存标注图像，用于调试"""
        if not HAS_CV2 or bgr is None:
            return
        vis = bgr.copy()
        COLOR_BGR = {
            "red":    (0,   0,   255),
            "blue":   (255, 0,   0),
            "green":  (0,   200, 0),
            "yellow": (0,   255, 255),
        }
        for obj in objects:
            x, y, w, h = obj.get("bbox_raw", (obj["pixel"][0]-20,
                                               obj["pixel"][1]-20, 40, 40))
            clr = COLOR_BGR.get(obj["color"], (128, 128, 128))
            cv2.rectangle(vis, (x, y), (x+w, y+h), clr, 2)
            label = f"{obj['color']} d={obj['depth_m']:.2f}m → {obj['bin']}"
            cv2.putText(vis, label, (x, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, clr, 2)
        cv2.imwrite(path, vis)
        print(f"[Vision] 调试图像已保存: {path}")
