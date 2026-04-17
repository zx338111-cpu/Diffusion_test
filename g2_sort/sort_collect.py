#!/usr/bin/env python3
"""
sort_collect.py — 物品分类整理场景：遥操数据采集

采集策略：
  - G2 进入被动拖拽模式（示教模式）
  - 操作员手动完成"识别物品 → 抓取 → 分类放入容器"的完整动作
  - 脚本在后台以 50Hz 记录：关节角 + 三路图像 + 当前语言指令
  - 每次抓放一个物品为一条 episode

数据目录结构：
  data/sort/
  ├── episode_0000/
  │   ├── states.npy          (T, 14) float32  关节角 motor_position
  │   ├── actions.npy         (T, 14) float32  与 states 相同（遥操即演示）
  │   ├── gripper.npy         (T, 1)  float32  夹爪位置 [0,1]
  │   ├── images_head.npy     (T, 224, 224, 3) uint8
  │   ├── images_hand_l.npy   (T, 224, 224, 3) uint8
  │   ├── images_hand_r.npy   (T, 224, 224, 3) uint8
  │   └── meta.json           { color, bin, prompt, num_frames, ... }
  └── ...

用法：
  source ~/.cache/agibot/app/env.sh
  python3 sort_collect.py --color red --bin left --save_dir ./data/sort
"""

import argparse
import json
import os
import sys
import time
import signal
from pathlib import Path
from datetime import datetime

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import agibot_gdk
except ImportError:
    print("❌ 未找到 agibot_gdk，请先 source ~/.cache/agibot/app/env.sh")
    sys.exit(1)

from sort_config import (
    ALL_ARM_JOINTS, CONTROL_HZ, FRAME_PERIOD,
    LANG_TEMPLATES, ITEM_TO_BIN, PI0_IMAGE_SIZE,
)
from sort_vision import decode_bgr


# ════════════════════════════════════════════════════════════
#  图像采集辅助
# ════════════════════════════════════════════════════════════

CAM_MAP = [
    (agibot_gdk.CameraType.kHeadColor,      "images_head"),
    (agibot_gdk.CameraType.kHandLeftColor,  "images_hand_l"),
    (agibot_gdk.CameraType.kHandRightColor, "images_hand_r"),
]
BLANK = np.zeros((PI0_IMAGE_SIZE, PI0_IMAGE_SIZE, 3), dtype=np.uint8)

def grab_images(camera) -> dict:
    """获取三路相机图像，返回 (224,224,3) uint8 dict"""
    imgs = {}
    for cam_type, key in CAM_MAP:
        try:
            raw = camera.get_latest_image(cam_type, 200.0)
            bgr = decode_bgr(raw)
            if bgr is not None and HAS_CV2:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (PI0_IMAGE_SIZE, PI0_IMAGE_SIZE))
                imgs[key] = rgb
            else:
                imgs[key] = BLANK.copy()
        except Exception:
            imgs[key] = BLANK.copy()
    return imgs


def grab_gripper(robot) -> float:
    """读取右侧夹爪位置 [0,1]"""
    try:
        es = robot.get_end_state()
        right_states = es.get("right_end_state", {}).get("end_states", [])
        if right_states:
            return float(right_states[0].get("position", 0.0))
    except Exception:
        pass
    return 0.0


# ════════════════════════════════════════════════════════════
#  主采集循环
# ════════════════════════════════════════════════════════════

class EpisodeRecorder:
    def __init__(self, robot, camera, prompt: str):
        self.robot   = robot
        self.camera  = camera
        self.prompt  = prompt
        self.frames  = []
        self._stop   = False

    def record(self) -> list:
        """50Hz 采集循环，Ctrl+C 结束"""
        self.frames = []
        self._stop  = False
        count       = 0
        next_t      = time.monotonic()

        print(f"\n  [REC] 开始采集 50Hz | 指令: {self.prompt}")
        print(f"  [REC] 进行示教操作... Ctrl+C 结束本 episode")

        try:
            while not self._stop:
                # ── 读关节（motor_position）──
                try:
                    js = self.robot.get_joint_states()
                    sm = {s['name']: s.get('motor_position', 0.0)
                          for s in js['states']}
                    qpos = [sm.get(n, 0.0) for n in ALL_ARM_JOINTS]
                except Exception:
                    qpos = [0.0] * 14

                # ── 读夹爪 ──
                gripper = grab_gripper(self.robot)

                # ── 读图像（每帧都读，图像内部有缓存） ──
                imgs = grab_images(self.camera)

                self.frames.append({
                    "qpos":    qpos,
                    "gripper": gripper,
                    "imgs":    imgs,
                })
                count += 1

                # ── 定频 ──
                next_t += FRAME_PERIOD
                sleep_t = next_t - time.monotonic()
                if sleep_t > 0:
                    time.sleep(sleep_t)
                else:
                    next_t = time.monotonic()

                if count % 100 == 0:
                    print(f"\r  [REC] {count}帧 / {count/CONTROL_HZ:.1f}s", end="", flush=True)

        except KeyboardInterrupt:
            print(f"\n  [REC] 采集结束，共 {count} 帧 ({count/CONTROL_HZ:.1f}s)")

        return self.frames


def save_episode(frames: list, save_dir: str, ep_idx: int,
                 color: str, bin_id: str, prompt: str) -> str:
    if not frames:
        print("  ⚠️  空 episode，跳过保存")
        return ""

    ep_dir = Path(save_dir) / f"episode_{ep_idx:04d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    T = len(frames)
    states   = np.array([f["qpos"]    for f in frames], dtype=np.float32)  # (T,14)
    gripper  = np.array([[f["gripper"]] for f in frames], dtype=np.float32) # (T,1)
    # action = state（遥操即目标）; 对于分类任务，夹爪动作 concat 到末尾
    actions  = np.concatenate([states, gripper], axis=1)  # (T,15)

    # ── 图像 ──
    img_h = np.array([f["imgs"]["images_head"]    for f in frames], dtype=np.uint8)
    img_l = np.array([f["imgs"]["images_hand_l"]  for f in frames], dtype=np.uint8)
    img_r = np.array([f["imgs"]["images_hand_r"]  for f in frames], dtype=np.uint8)

    np.save(ep_dir / "states.npy",       states)
    np.save(ep_dir / "actions.npy",      actions)
    np.save(ep_dir / "gripper.npy",      gripper)
    np.save(ep_dir / "images_head.npy",  img_h)
    np.save(ep_dir / "images_hand_l.npy", img_l)
    np.save(ep_dir / "images_hand_r.npy", img_r)

    meta = {
        "episode_idx":  ep_idx,
        "num_frames":   T,
        "duration_s":   T / CONTROL_HZ,
        "color":        color,
        "bin":          bin_id,
        "prompt":       prompt,
        "state_dim":    14,
        "action_dim":   15,   # 14 臂关节 + 1 夹爪
        "joint_names":  ALL_ARM_JOINTS,
        "control_hz":   CONTROL_HZ,
        "image_size":   PI0_IMAGE_SIZE,
        "created":      datetime.now().isoformat(),
    }
    with open(ep_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    mb = sum(p.stat().st_size for p in ep_dir.iterdir()) / 1024 / 1024
    print(f"  💾 episode_{ep_idx:04d}: {T}帧  {mb:.1f}MB  → {ep_dir}")
    return str(ep_dir)


def print_summary(save_dir: str):
    metas = sorted(Path(save_dir).glob("episode_*/meta.json"))
    if not metas:
        print("  （暂无数据）")
        return
    total_f = 0
    counts  = {}
    for p in metas:
        m = json.load(open(p))
        total_f += m["num_frames"]
        c = m.get("color", "?")
        counts[c] = counts.get(c, 0) + 1
    print(f"  共 {len(metas)} 条 episode，{total_f} 帧（{total_f/CONTROL_HZ/60:.1f} 分钟）")
    for c, n in sorted(counts.items()):
        print(f"    {c:10s}: {n} 条")


# ════════════════════════════════════════════════════════════
#  主函数
# ════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--color",    choices=list(LANG_TEMPLATES.keys()),
                    default="red",  help="当前采集的物品颜色")
    ap.add_argument("--bin",      choices=["left", "right"],
                    default=None,   help="目标容器（不填则从 ITEM_TO_BIN 自动推断）")
    ap.add_argument("--save_dir", default="./data/sort")
    ap.add_argument("--min_frames", type=int, default=50,
                    help="episode 最少帧数（默认50=1秒）")
    args = ap.parse_args()

    bin_id = args.bin or ITEM_TO_BIN.get(args.color, "right")
    prompt = LANG_TEMPLATES.get(args.color, LANG_TEMPLATES["unknown"])
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  G2 分类整理 — 数据采集")
    print(f"  物品颜色: {args.color}  →  容器: {bin_id}")
    print(f"  π0 指令:  {prompt}")
    print(f"  保存目录: {args.save_dir}")
    print("=" * 62)

    # ── GDK 初始化 ──
    assert agibot_gdk.gdk_init() == agibot_gdk.GDKRes.kSuccess, "GDK init 失败"
    robot  = agibot_gdk.Robot()
    camera = agibot_gdk.Camera()
    time.sleep(2.0)
    print("✅ GDK 就绪\n")

    print("📂 当前数据集:")
    print_summary(args.save_dir)

    existing = list(Path(args.save_dir).glob("episode_*/"))
    ep_idx   = len(existing)

    try:
        while True:
            print(f"\n{'─'*62}")
            print(f"  准备采集 episode_{ep_idx:04d}（颜色={args.color}）")
            print(f"  将物品放到桌面，机器人调到初始位姿")
            print(f"  按 Enter 开始，q+Enter 退出")
            user = input("  > ").strip().lower()
            if user == "q":
                break

            rec    = EpisodeRecorder(robot, camera, prompt)
            frames = rec.record()

            if len(frames) < args.min_frames:
                print(f"  ⚠️  仅 {len(frames)} 帧 < {args.min_frames}，丢弃")
                continue

            save_episode(frames, args.save_dir, ep_idx,
                         args.color, bin_id, prompt)
            ep_idx += 1

            print("\n📊 当前数据集:")
            print_summary(args.save_dir)

    except KeyboardInterrupt:
        print("\n⚠️  中断退出")
    finally:
        camera.close_camera()
        agibot_gdk.gdk_release()
        print(f"\n✅ 数据保存在: {args.save_dir}")
        print(f"   下一步: python3 sort_convert.py --input_dir {args.save_dir}")


if __name__ == "__main__":
    main()
