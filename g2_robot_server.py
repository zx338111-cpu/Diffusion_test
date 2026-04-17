#!/usr/bin/env python3
"""
G2 机器人服务端 v3 — 支持夹爪录制

改动 vs v2:
  - get_obs() 增加夹爪状态读取
  - action = 关节位置 + 夹爪位置
  - 左臂抓瓶子: action_dim = 7 (关节) + 1 (夹爪) = 8

用法:
  采集: python3 g2_robot_server.py --mode collect -o data/bottle_grasp --cameras head_color --joints left_arm
  推理: python3 g2_robot_server.py --mode infer --policy-ip 10.42.1.200 --joints left_arm
"""

import os
import sys
import time
import argparse
import pickle
import numpy as np
from typing import Dict, List, Optional

import agibot_gdk

try:
    import zmq
    HAS_ZMQ = True
except ImportError:
    HAS_ZMQ = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import zarr
    HAS_ZARR = True
except ImportError:
    HAS_ZARR = False


# ═══════════════════════════════════════════════════════════
# 关节和夹爪定义
# ═══════════════════════════════════════════════════════════

ALL_JOINT_NAMES = [
    "idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3",
    "idx04_body_joint4", "idx05_body_joint5",
    "idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3",
    "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
    "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
    "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3",
    "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
]

LEFT_ARM_JOINTS  = ALL_JOINT_NAMES[8:15]   # 7 joints
RIGHT_ARM_JOINTS = ALL_JOINT_NAMES[15:22]  # 7 joints
BIMANUAL_JOINT_NAMES = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS

JOINT_LIMITS = {
    "idx21_arm_l_joint1": (-3.072, 3.072), "idx22_arm_l_joint2": (-2.060, 2.060),
    "idx23_arm_l_joint3": (-3.072, 3.072), "idx24_arm_l_joint4": (-2.496, 1.012),
    "idx25_arm_l_joint5": (-3.072, 3.072), "idx26_arm_l_joint6": (-1.012, 1.012),
    "idx27_arm_l_joint7": (-1.536, 1.536),
    "idx61_arm_r_joint1": (-3.072, 3.072), "idx62_arm_r_joint2": (-2.060, 2.060),
    "idx63_arm_r_joint3": (-3.072, 3.072), "idx64_arm_r_joint4": (-2.496, 1.012),
    "idx65_arm_r_joint5": (-3.072, 3.072), "idx66_arm_r_joint6": (-1.012, 1.012),
    "idx67_arm_r_joint7": (-1.536, 1.536),
}

CAMERA_TYPE_MAP = {
    "head_color":        agibot_gdk.CameraType.kHeadColor,
    "head_stereo_left":  agibot_gdk.CameraType.kHeadStereoLeft,
    "head_stereo_right": agibot_gdk.CameraType.kHeadStereoRight,
    "hand_left":         agibot_gdk.CameraType.kHandLeftColor,
    "hand_right":        agibot_gdk.CameraType.kHandRightColor,
    "head_depth":        agibot_gdk.CameraType.kHeadDepth,
}

JOINT_GROUP_MAP = {
    "bimanual":  BIMANUAL_JOINT_NAMES,
    "left_arm":  LEFT_ARM_JOINTS,
    "right_arm": RIGHT_ARM_JOINTS,
}


# ═══════════════════════════════════════════════════════════
# 观测采集器 (含夹爪)
# ═══════════════════════════════════════════════════════════

class G2ObsCollector:
    def __init__(self, camera_names, control_joints, arm_side="left",
                 image_w=320, image_h=240):
        """
        Args:
            arm_side: "left" 或 "right", 决定读取哪只手的夹爪
        """
        self.camera_names = camera_names
        self.control_joints = control_joints
        self.arm_side = arm_side
        self.image_w = image_w
        self.image_h = image_h

        print("[G2] 初始化 GDK...")
        agibot_gdk.gdk_init()
        time.sleep(0.5)

        print("[G2] 初始化 Robot...")
        self.robot = agibot_gdk.Robot()
        time.sleep(1.0)

        if camera_names:
            print("[G2] 初始化 Camera...")
            self.camera = agibot_gdk.Camera()
            time.sleep(2.0)
        else:
            self.camera = None

        print("[G2] 初始化完成!\n")

    def get_gripper_position(self) -> float:
        """
        读取夹爪当前位置

        Returns:
            float: 夹爪位置 (rad), 0=张开, 正值=闭合
        """
        try:
            end_state = self.robot.get_end_state()
            side_key = f"{self.arm_side}_end_state"
            state = end_state[side_key]
            if state["end_states"]:
                return float(np.clip(state["end_states"][0]["position"], 0.0, 1.0))
            return 0.0
        except Exception as e:
            # 如果读不到, 返回 0
            return 0.0

    def get_obs(self):
        """
        采集完整观测, 包含夹爪状态

        Returns:
            {
                "timestamp": float,
                "joint_positions": np.array (22,),
                "control_joint_positions": np.array (7,),
                "gripper_position": float,
                "action": np.array (8,),   # 7关节 + 1夹爪
                "images": {"camera_0": np.array (H,W,3)}
            }
        """
        obs = {"timestamp": time.time()}

        # 全部关节
        joint_states = self.robot.get_joint_states()
        all_names = [s["name"] for s in joint_states["states"]]
        all_pos = np.array([s["motor_position"] for s in joint_states["states"]],
                           dtype=np.float64)
        obs["joint_positions"] = all_pos
        obs["joint_names"] = all_names

        # 被控关节
        name_to_idx = {n: i for i, n in enumerate(all_names)}
        ctrl_pos = [all_pos[name_to_idx[jn]] if jn in name_to_idx else 0.0
                    for jn in self.control_joints]
        ctrl_pos = np.array(ctrl_pos, dtype=np.float64)
        obs["control_joint_positions"] = ctrl_pos

        # 夹爪
        gripper = self.get_gripper_position()
        obs["gripper_position"] = gripper

        # action = 关节位置 + 夹爪位置
        obs["action"] = np.append(ctrl_pos, gripper)

        # 图像
        obs["images"] = {}
        for i, cam_name in enumerate(self.camera_names):
            img = self._get_image(cam_name)
            obs["images"][f"camera_{i}"] = img if img is not None else \
                np.zeros((self.image_h, self.image_w, 3), dtype=np.uint8)
        return obs

    def _get_image(self, cam_name):
        if self.camera is None:
            return None
        cam_type = CAMERA_TYPE_MAP.get(cam_name)
        if cam_type is None:
            return None
        img = self.camera.get_latest_image(cam_type, 1000.0)
        if img is None:
            return None
        try:
            data = np.array(img.data, dtype=np.uint8)
            h, w = img.height, img.width
            if len(data) == h * w * 3:
                image = data.reshape((h, w, 3))
            elif HAS_CV2:
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is not None:
                    image = image[:, :, ::-1].copy()
                else:
                    return None
            else:
                return None
            if (w, h) != (self.image_w, self.image_h) and HAS_CV2:
                image = cv2.resize(image, (self.image_w, self.image_h))
            return image
        except Exception as e:
            print(f"[G2] 图像解码失败 ({cam_name}): {e}")
            return None

    def execute_action(self, action, velocity=0.3, lifetime=1.0):
        """
        执行动作: action = [7个关节位置, 1个夹爪位置]
        """
        n = len(self.control_joints)

        # 关节控制
        positions = action[:n].tolist()
        safe = []
        for name, pos in zip(self.control_joints, positions):
            lo, hi = JOINT_LIMITS.get(name, (-999, 999))
            safe.append(float(np.clip(pos, lo, hi)))

        req = agibot_gdk.JointControlReq()
        req.life_time = lifetime
        req.joint_names = list(self.control_joints)
        req.joint_positions = safe
        req.joint_velocities = [velocity]
        self.robot.joint_control_request(req)

        # 夹爪控制
        if len(action) > n:
            gripper_pos = float(action[n])
            try:
                ee_action = {}
                if self.arm_side == "left":
                    ee_action["left_ee_state"] = {"joint_position": gripper_pos}
                else:
                    ee_action["right_ee_state"] = {"joint_position": gripper_pos}
                self.robot.move_ee_pos(ee_action)
            except Exception as e:
                pass  # 夹爪失败不中断

    def is_safe(self):
        try:
            s = self.robot.get_whole_body_status()
            return not (s.get("left_arm_estop") or s.get("right_arm_estop") or
                        s.get("left_arm_error", 0) != 0 or s.get("right_arm_error", 0) != 0)
        except Exception:
            return False

    def release(self):
        try:
            agibot_gdk.gdk_release()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════
# 数据采集
# ═══════════════════════════════════════════════════════════

def run_data_collection(args):
    import select
    import termios

    control_joints = JOINT_GROUP_MAP[args.joints]
    arm_side = "left" if args.joints == "left_arm" else \
               "right" if args.joints == "right_arm" else "left"

    collector = G2ObsCollector(
        camera_names=args.cameras,
        control_joints=control_joints,
        arm_side=arm_side,
        image_w=args.img_w, image_h=args.img_h,
    )

    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    video_dir = os.path.join(output_dir, "videos")
    os.makedirs(video_dir, exist_ok=True)

    # 测试读一帧, 显示信息
    test_obs = collector.get_obs()
    action_dim = len(test_obs["action"])
    print(f"  动作维度: {action_dim} (关节{len(control_joints)} + 夹爪1)")
    print(f"  当前夹爪位置: {test_obs['gripper_position']:.4f}")
    print(f"  当前关节: {test_obs['control_joint_positions'].round(3)}")
    print()

    # 统计已有 episode
    if HAS_ZARR:
        zarr_path = os.path.join(output_dir, "replay_buffer.zarr")
        zarr_root = zarr.open(zarr_path, mode="a")
        if "data" not in zarr_root:
            zarr_root.create_group("data")
        if "meta" not in zarr_root:
            zarr_root.create_group("meta")
        episode_count = len(zarr_root["meta"]["episode_ends"][:]) \
            if "episode_ends" in zarr_root["meta"] else 0
    else:
        episode_count = len([f for f in os.listdir(output_dir)
                             if f.startswith("episode_") and f.endswith(".npz")])

    # 终端
    fd = sys.stdin.fileno()
    old_term = termios.tcgetattr(fd)
    new_term = termios.tcgetattr(fd)
    new_term[3] = new_term[3] & ~(termios.ICANON | termios.ECHO)
    new_term[6][termios.VMIN] = 0
    new_term[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, new_term)

    dt = 1.0 / args.freq
    is_recording = False
    ep_actions = []
    ep_joints = []
    ep_timestamps = []
    video_writers = {}

    print("=" * 55)
    print("  G2 数据采集 — 左臂抓水瓶")
    print("=" * 55)
    print(f"  输出: {output_dir}")
    print(f"  已有: {episode_count} 个 episode")
    print(f"  动作: {action_dim} 维 (左臂7关节 + 夹爪)")
    print(f"  相机: {args.cameras}")
    print(f"  频率: {args.freq} Hz")
    print()
    print("  [C] 开始录制   [S] 停止录制   [Q] 退出")
    print()
    print("  操作流程:")
    print("    1. 把水瓶放到桌面 (每次换位置!)")
    print("    2. 按 C 开始录制")
    print("    3. 用 VR 操控左臂抓水瓶")
    print("    4. 抓稳后按 S 停止")
    print("    5. 放回水瓶, 换位置, 重复")
    print("=" * 55)

    try:
        while True:
            t0 = time.monotonic()

            # 键盘
            if select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.read(1).lower()
                if key == "q":
                    break

                elif key == "c" and not is_recording:
                    is_recording = True
                    ep_actions = []
                    ep_joints = []
                    ep_timestamps = []

                    if HAS_CV2 and args.cameras:
                        ep_vdir = os.path.join(video_dir, str(episode_count))
                        os.makedirs(ep_vdir, exist_ok=True)
                        for i, cam in enumerate(args.cameras):
                            vpath = os.path.join(ep_vdir, f"{i}.mp4")
                            video_writers[cam] = cv2.VideoWriter(
                                vpath, cv2.VideoWriter_fourcc(*"mp4v"),
                                args.freq, (args.img_w, args.img_h))

                    print(f"\n  🔴 Episode {episode_count} 录制开始!")

                elif key == "s" and is_recording:
                    is_recording = False
                    for w in video_writers.values():
                        w.release()
                    video_writers.clear()

                    n = len(ep_timestamps)
                    if n < 5:
                        print(f"  ⚠️ 只有 {n} 帧, 丢弃")
                        continue

                    # 保存
                    actions = np.array(ep_actions, dtype=np.float64)
                    joints = np.array(ep_joints, dtype=np.float64)
                    timestamps = np.array(ep_timestamps, dtype=np.float64)

                    if HAS_ZARR:
                        # 追加到 zarr
                        for key_name, arr in [("action", actions),
                                               ("joint_positions", joints),
                                               ("timestamp", timestamps)]:
                            if key_name not in zarr_root["data"]:
                                zarr_root["data"][key_name] = arr
                            else:
                                old = zarr_root["data"][key_name][:]
                                zarr_root["data"][key_name] = np.concatenate([old, arr])

                        total = len(zarr_root["data"]["timestamp"])
                        if "episode_ends" not in zarr_root["meta"]:
                            zarr_root["meta"]["episode_ends"] = np.array([total], dtype=np.int64)
                        else:
                            ends = zarr_root["meta"]["episode_ends"][:]
                            zarr_root["meta"]["episode_ends"] = np.append(ends, total)
                    else:
                        # 保存 npz
                        npz_path = os.path.join(output_dir, f"episode_{episode_count:04d}.npz")
                        np.savez(npz_path, action=actions,
                                 joint_positions=joints, timestamp=timestamps)
                        total = n

                    # 打印摘要
                    print(f"  ✅ Episode {episode_count}: {n} 步")
                    print(f"     action范围: [{actions.min():.3f}, {actions.max():.3f}]")
                    print(f"     夹爪范围:   [{actions[:, -1].min():.3f}, {actions[:, -1].max():.3f}]")
                    episode_count += 1

            # 录制一帧
            if is_recording:
                obs = collector.get_obs()
                ep_actions.append(obs["action"])         # 7关节 + 1夹爪
                ep_joints.append(obs["joint_positions"])  # 22关节
                ep_timestamps.append(obs["timestamp"])

                # 视频
                for i, cam in enumerate(args.cameras):
                    if cam in video_writers:
                        img = obs["images"].get(f"camera_{i}")
                        if img is not None:
                            video_writers[cam].write(img[:, :, ::-1])

                n = len(ep_timestamps)
                if n % 50 == 0:
                    g = obs["gripper_position"]
                    print(f"     🔴 {n} 帧 | 夹爪={g:.3f}")

            # 定频
            elapsed = time.monotonic() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        print("\n  中断!")
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old_term)
        for w in video_writers.values():
            w.release()
        collector.release()

        print(f"\n  采集结束. 共 {episode_count} 个 episode.")
        print(f"  数据: {output_dir}")
        print(f"\n  下一步:")
        print(f"    scp -r {output_dir} user@10.42.1.200:~/diffusion_policy-main/data/")


# ═══════════════════════════════════════════════════════════
# 推理模式
# ═══════════════════════════════════════════════════════════

def run_inference(args):
    if not HAS_ZMQ:
        print("需要 pyzmq: pip install pyzmq")
        return

    control_joints = JOINT_GROUP_MAP[args.joints]
    arm_side = "left" if args.joints == "left_arm" else "right"

    collector = G2ObsCollector(
        camera_names=args.cameras,
        control_joints=control_joints,
        arm_side=arm_side,
        image_w=args.img_w, image_h=args.img_h,
    )

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    addr = f"tcp://{args.policy_ip}:{args.port}"
    sock.connect(addr)
    sock.setsockopt(zmq.RCVTIMEO, 5000)
    sock.setsockopt(zmq.SNDTIMEO, 2000)

    print(f"\n[G2 推理] 连接 → {addr}")
    print(f"  手臂: {arm_side}")
    print(f"  速度: {args.velocity} rad/s")
    print(f"  时长: {args.max_duration} s")
    print(f"  ⚠️ 准备好急停按钮!\n")

    dt = 1.0 / args.freq
    t_start = time.monotonic()
    steps = 0

    try:
        while True:
            t0 = time.monotonic()
            if t0 - t_start > args.max_duration:
                print(f"\n  ⏱ 达到 {args.max_duration}s")
                break
            if not collector.is_safe():
                print("\n  🛑 急停/错误!")
                break

            obs = collector.get_obs()

            send_data = {
                "timestamp": obs["timestamp"],
                "joint_positions": obs["joint_positions"],
                "control_joint_positions": obs["control_joint_positions"],
                "gripper_position": obs["gripper_position"],
                "images": {},
            }
            for k, img in obs["images"].items():
                if HAS_CV2:
                    _, enc = cv2.imencode(".jpg", img[:, :, ::-1],
                                          [cv2.IMWRITE_JPEG_QUALITY, 80])
                    send_data["images"][k] = enc.tobytes()
                else:
                    send_data["images"][k] = img.tobytes()

            try:
                sock.send(pickle.dumps(send_data))
                resp = pickle.loads(sock.recv())
            except zmq.Again:
                print("\n  超时...")
                continue
            except Exception as e:
                print(f"\n  通信错误: {e}")
                continue

            if resp.get("status") != "ok":
                print(f"\n  4080错误: {resp.get('error')}")
                continue

            action = np.array(resp["action"], dtype=np.float64)
            collector.execute_action(action, velocity=args.velocity)
            steps += 1

            if steps % 10 == 0:
                elapsed = time.monotonic() - t_start
                g = obs["gripper_position"]
                print(f"\r  [{elapsed:.1f}s] 步骤 {steps} | 夹爪={g:.3f}", end="")

            wait = dt - (time.monotonic() - t0)
            if wait > 0:
                time.sleep(wait)

    except KeyboardInterrupt:
        print("\n  中断!")
    finally:
        sock.close()
        ctx.term()
        collector.release()
        print(f"\n  推理结束. 共 {steps} 步.")


# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="G2 机器人服务端 v3 (含夹爪)")
    parser.add_argument("--mode", choices=["collect", "infer"], required=True)
    parser.add_argument("--cameras", nargs="+", default=["head_color"],
                        choices=list(CAMERA_TYPE_MAP.keys()))
    parser.add_argument("--joints", default="left_arm",
                        choices=list(JOINT_GROUP_MAP.keys()))
    parser.add_argument("--freq", type=float, default=10.0)
    parser.add_argument("--img-w", type=int, default=320)
    parser.add_argument("--img-h", type=int, default=240)
    parser.add_argument("-o", "--output", default="data/bottle_grasp")
    parser.add_argument("--policy-ip", default="10.42.1.200")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--velocity", type=float, default=0.3)
    parser.add_argument("--max-duration", type=float, default=60.0)
    args = parser.parse_args()

    if args.mode == "collect":
        run_data_collection(args)
    elif args.mode == "infer":
        run_inference(args)

if __name__ == "__main__":
    main()
