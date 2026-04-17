#!/usr/bin/env python3
"""G2 末端位姿数据采集脚本 v2 - 独立线程采集"""

import os, sys, time, threading, argparse
import numpy as np
import agibot_gdk

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

import tty, termios, select

CAMERA_TYPE_MAP = {
    "head_color": agibot_gdk.CameraType.kHeadColor,
    "hand_left":  agibot_gdk.CameraType.kHandLeftColor,
}

def get_image(camera, cam_name, img_w, img_h):
    cam_type = CAMERA_TYPE_MAP.get(cam_name)
    if cam_type is None: return None
    img = camera.get_latest_image(cam_type, 500.0)
    if img is None: return None
    try:
        data = np.array(img.data, dtype=np.uint8)
        h, w = img.height, img.width
        if len(data) == h * w * 3:
            image = data.reshape((h, w, 3))
        elif HAS_CV2:
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is not None: image = image[:,:,::-1].copy()
            else: return None
        else: return None
        if (w, h) != (img_w, img_h) and HAS_CV2:
            image = cv2.resize(image, (img_w, img_h))
        return image
    except: return None

def get_end_pose(tf):
    t = tf.get_tf_from_base_link("arm_l_end_link")
    return np.array([
        t.translation.x, t.translation.y, t.translation.z,
        t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w
    ], dtype=np.float32)

def get_gripper(robot):
    try:
        es = robot.get_end_state()
        states = es.get("left_end_state", {}).get("end_states", [])
        if states:
            return float(np.clip(states[0].get("position", 0.0), 0, 1))
    except: pass
    return 0.0

def save_episode(out_dir, ep_idx, frames, cameras):
    ep_dir = os.path.join(out_dir, f"episode_{ep_idx:04d}")
    os.makedirs(ep_dir, exist_ok=True)
    actions = np.array([f["action"] for f in frames], dtype=np.float32)
    states  = np.array([f["state"]  for f in frames], dtype=np.float32)
    np.save(os.path.join(ep_dir, "actions.npy"), actions)
    np.save(os.path.join(ep_dir, "states.npy"),  states)
    for i, cam_name in enumerate(cameras):
        imgs = [f["images"][i] for f in frames if f["images"][i] is not None]
        if not imgs or not HAS_CV2: continue
        h, w = imgs[0].shape[:2]
        vpath = os.path.join(ep_dir, f"camera_{i}.mp4")
        writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
        for img in imgs:
            writer.write(img[:,:,::-1])
        writer.release()
    print(f"\n  ✅ Episode {ep_idx} 已保存: {len(frames)} 步")
    print(f"     末端范围: x[{actions[:,0].min():.3f},{actions[:,0].max():.3f}] "
          f"y[{actions[:,1].min():.3f},{actions[:,1].max():.3f}] "
          f"z[{actions[:,2].min():.3f},{actions[:,2].max():.3f}]")
    print(f"     夹爪范围: [{actions[:,7].min():.3f},{actions[:,7].max():.3f}]")
    return len(frames)

def collect_loop(robot, camera, tf, args, state):
    """独立线程：持续采集数据"""
    dt = 1.0 / args.freq
    while not state["quit"]:
        t0 = time.monotonic()
        if state["recording"]:
            try:
                pose = get_end_pose(tf)
                gripper = get_gripper(robot)
                action = np.append(pose, gripper)
                js = robot.get_joint_states()
                joint_pos = np.array([s["motor_position"] for s in js["states"]], dtype=np.float32)
                images = [get_image(camera, cn, args.img_w, args.img_h)
                          for cn in args.cameras]
                state["frames"].append({
                    "action": action,
                    "state": np.concatenate([pose, [gripper]]),
                    "joint_positions": joint_pos,
                    "images": images,
                })
                n = len(state["frames"])
                if n % 50 == 0:
                    print(f"\r     🔴 {n} 帧 | pos=({pose[0]:.3f},{pose[1]:.3f},{pose[2]:.3f}) 夹爪={gripper:.3f}", end="", flush=True)
            except Exception as e:
                print(f"\n  采集出错: {e}")
        wait = dt - (time.monotonic() - t0)
        if wait > 0:
            time.sleep(wait)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="data/cartesian_grasp")
    parser.add_argument("--cameras", nargs="+", default=["head_color", "hand_left"])
    parser.add_argument("--freq", type=float, default=10.0)
    parser.add_argument("--img-w", type=int, default=320)
    parser.add_argument("--img-h", type=int, default=240)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    existing = [d for d in os.listdir(args.output) if d.startswith("episode_")]
    ep_idx = len(existing)

    print("[G2] 初始化...")
    agibot_gdk.gdk_init(); time.sleep(0.5)
    robot = agibot_gdk.Robot(); time.sleep(1.0)
    camera = agibot_gdk.Camera(); time.sleep(2.0)
    tf = agibot_gdk.TF(); time.sleep(1.0)
    print("[G2] 初始化完成!")

    try:
        robot.move_head_joint([0.0, 0.0, 0.3], [0.2, 0.2, 0.2])
        time.sleep(1.5)
        print("[G2] 已低头")
    except: pass

    pose = get_end_pose(tf)
    print(f"当前末端位姿: pos=({pose[0]:.3f},{pose[1]:.3f},{pose[2]:.3f})")

    print(f"""
=======================================================
  G2 末端位姿数据采集 v2
=======================================================
  输出: {args.output}  已有: {ep_idx} 个 episode
  [C] 开始录制   [S] 停止录制   [Q] 退出
=======================================================
""")

    state = {"recording": False, "frames": [], "quit": False}

    # 启动采集线程
    t = threading.Thread(target=collect_loop,
                         args=(robot, camera, tf, args, state), daemon=True)
    t.start()

    # 主线程处理按键（非阻塞）
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    total_steps = 0
    try:
        tty.setraw(fd)
        while True:
            # 非阻塞检测按键
            if select.select([sys.stdin], [], [], 0.05)[0]:
                key = sys.stdin.read(1).lower()
                if key == 'c' and not state["recording"]:
                    state["frames"] = []
                    state["recording"] = True
                    print(f"\n  🔴 Episode {ep_idx} 录制开始! (按S停止)")
                elif key == 's' and state["recording"]:
                    state["recording"] = False
                    frames = state["frames"].copy()
                    if len(frames) < 5:
                        print(f"\n  ⚠️ 只有{len(frames)}帧，太少了，丢弃。重新按C开始。")
                    else:
                        steps = save_episode(args.output, ep_idx, frames, args.cameras)
                        total_steps += steps
                        ep_idx += 1
                        print(f"  共 {ep_idx} 个episode. 按C继续或Q退出")
                elif key == 'q':
                    break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    state["quit"] = True
    print(f"\n采集结束. 共 {ep_idx} 个 episode, {total_steps} 步")
    try: agibot_gdk.gdk_release()
    except: pass

if __name__ == "__main__":
    main()
