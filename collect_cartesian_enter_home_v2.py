#!/usr/bin/env python3
import os, sys, time, json, threading, argparse, select, tty, termios
import numpy as np
import agibot_gdk

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

CAMERA_TYPE_MAP = {
    "head_color": agibot_gdk.CameraType.kHeadColor,
    "hand_left": agibot_gdk.CameraType.kHandLeftColor,
}

DEFAULT_HOME_POSE = np.array([
    0.3045, 0.3740, 0.7955,
    -0.4474, 0.5066, -0.5361, 0.5058
], dtype=np.float32)
DEFAULT_HOME_GRIPPER = 0.0
DEFAULT_LEFT_TOOL_TYPE = "omnipicker"


def normalize_quat(q):
    q = np.array(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def get_image(camera, cam_name, img_w, img_h):
    cam_type = CAMERA_TYPE_MAP.get(cam_name)
    if cam_type is None:
        return None
    img = camera.get_latest_image(cam_type, 500.0)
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
        if (w, h) != (img_w, img_h) and HAS_CV2:
            image = cv2.resize(image, (img_w, img_h))
        return image
    except Exception:
        return None


def get_end_pose(tf):
    t = tf.get_tf_from_base_link("arm_l_end_link")
    q = normalize_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
    return np.array([
        t.translation.x, t.translation.y, t.translation.z,
        q[0], q[1], q[2], q[3]
    ], dtype=np.float32)


def get_right_end_pose(tf):
    t = tf.get_tf_from_base_link("arm_r_end_link")
    q = normalize_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
    return np.array([
        t.translation.x, t.translation.y, t.translation.z,
        q[0], q[1], q[2], q[3]
    ], dtype=np.float32)


def get_gripper(robot):
    try:
        es = robot.get_end_state()
        states = es.get("left_end_state", {}).get("end_states", [])
        if states:
            return float(np.clip(states[0].get("position", 0.0), 0.0, 1.0))
    except Exception:
        pass
    return 0.0


def set_left_gripper(robot, value):
    value = float(np.clip(value, 0.0, 1.0))
    js = agibot_gdk.JointStates()
    js.group = "left_tool"
    js.target_type = DEFAULT_LEFT_TOOL_TYPE
    state = agibot_gdk.JointState()
    state.position = value
    js.states = [state]
    js.nums = 1
    try:
        return robot.move_ee_pos(js)
    except Exception as e:
        print(f"\n  夹爪控制失败: {e}")
        return None


def lerp3(a, b, t):
    return [a[i] + (b[i] - a[i]) * t for i in range(3)]


def slerp(q1, q2, t):
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)
    dot = np.clip(np.dot(q1, q2), -1.0, 1.0)
    if dot < 0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        return normalize_quat(q1 + t * (q2 - q1))
    theta0 = np.arccos(dot)
    theta = theta0 * t
    sin_theta = np.sin(theta)
    sin_theta0 = np.sin(theta0)
    s1 = np.cos(theta) - dot * sin_theta / sin_theta0
    s2 = sin_theta / sin_theta0
    return normalize_quat(s1 * q1 + s2 * q2)


def servo_move(robot, tf, target_pose, gripper_val, duration=0.5, rate_hz=50, lifetime=0.2):
    target_pose = np.array(target_pose, dtype=np.float64)
    target_pose[3:7] = normalize_quat(target_pose[3:7])
    cur = get_end_pose(tf).astype(np.float64)
    right = get_right_end_pose(tf).astype(np.float64)

    cur_pos, cur_q = cur[:3].tolist(), cur[3:7].tolist()
    right_pos, right_q = right[:3].tolist(), right[3:7].tolist()
    tgt_pos, tgt_q = target_pose[:3].tolist(), target_pose[3:7].tolist()

    steps = max(1, int(duration * rate_hz))
    period = 1.0 / rate_hz
    next_t = time.monotonic()

    for i in range(steps):
        alpha = (i + 1) / steps
        ip = lerp3(cur_pos, tgt_pos, alpha)
        iq = slerp(cur_q, tgt_q, alpha)

        end_pose = agibot_gdk.EndEffectorPose()
        end_pose.life_time = lifetime
        end_pose.group = int(agibot_gdk.EndEffectorControlGroup.kBothArms)

        end_pose.left_end_effector_pose.position.x = float(ip[0])
        end_pose.left_end_effector_pose.position.y = float(ip[1])
        end_pose.left_end_effector_pose.position.z = float(ip[2])
        end_pose.left_end_effector_pose.orientation.x = float(iq[0])
        end_pose.left_end_effector_pose.orientation.y = float(iq[1])
        end_pose.left_end_effector_pose.orientation.z = float(iq[2])
        end_pose.left_end_effector_pose.orientation.w = float(iq[3])

        end_pose.right_end_effector_pose.position.x = float(right_pos[0])
        end_pose.right_end_effector_pose.position.y = float(right_pos[1])
        end_pose.right_end_effector_pose.position.z = float(right_pos[2])
        end_pose.right_end_effector_pose.orientation.x = float(right_q[0])
        end_pose.right_end_effector_pose.orientation.y = float(right_q[1])
        end_pose.right_end_effector_pose.orientation.z = float(right_q[2])
        end_pose.right_end_effector_pose.orientation.w = float(right_q[3])

        try:
            robot.end_effector_pose_control(end_pose)
        except Exception as e:
            print(f"\n  末端控制失败: {e}")

        next_t += period
        wait = next_t - time.monotonic()
        if wait > 0:
            time.sleep(wait)

    return set_left_gripper(robot, gripper_val)


def pose_pos_error(cur_pose, tgt_pose):
    return float(np.linalg.norm(cur_pose[:3] - tgt_pose[:3]))


def move_to_home(robot, tf, home_pose, home_gripper, first_duration=3.0, retry_duration=1.2, pos_tol=0.01, max_retry=4):
    start = get_end_pose(tf)
    print("\n[G2] 返回 home...")
    print(f"[G2] 当前位姿: pos=({start[0]:.3f},{start[1]:.3f},{start[2]:.3f})")
    print(f"[G2] 目标 home: pos=({home_pose[0]:.3f},{home_pose[1]:.3f},{home_pose[2]:.3f})")
    for k in range(max_retry):
        dur = first_duration if k == 0 else retry_duration
        grip_res = servo_move(robot, tf, home_pose, home_gripper, duration=dur, rate_hz=50, lifetime=0.2)
        time.sleep(0.8)
        cur = get_end_pose(tf)
        err = pose_pos_error(cur, home_pose)
        print(f"[G2] home修正#{k+1}: pos=({cur[0]:.3f},{cur[1]:.3f},{cur[2]:.3f}) err={err:.3f}m grip_res={grip_res}")
        if err <= pos_tol:
            print("[G2] home 已对齐，夹爪已张开")
            return True
    print("[G2] 警告：home 仍未完全对齐，但已尽量返回")
    return False


def save_episode(out_dir, ep_idx, frames, cameras, freq):
    ep_dir = os.path.join(out_dir, f"episode_{ep_idx:04d}")
    os.makedirs(ep_dir, exist_ok=True)
    actions = np.array([f["action"] for f in frames], dtype=np.float32)
    states = np.array([f["state"] for f in frames], dtype=np.float32)
    joints = np.array([f["joint_positions"] for f in frames], dtype=np.float32)
    np.save(os.path.join(ep_dir, "actions.npy"), actions)
    np.save(os.path.join(ep_dir, "states.npy"), states)
    np.save(os.path.join(ep_dir, "joint_positions.npy"), joints)
    with open(os.path.join(ep_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"num_steps": len(frames), "freq": freq, "cameras": list(cameras)}, f, ensure_ascii=False, indent=2)

    for i, _ in enumerate(cameras):
        imgs = [f["images"][i] for f in frames if f["images"][i] is not None]
        if not imgs or not HAS_CV2:
            continue
        h, w = imgs[0].shape[:2]
        vpath = os.path.join(ep_dir, f"camera_{i}.mp4")
        writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), freq, (w, h))
        for img in imgs:
            writer.write(img[:, :, ::-1])
        writer.release()

    print(f"  ✅ Episode {ep_idx} 已保存: {len(frames)} 步")
    print(f"     末端范围: x[{actions[:,0].min():.3f},{actions[:,0].max():.3f}] y[{actions[:,1].min():.3f},{actions[:,1].max():.3f}] z[{actions[:,2].min():.3f},{actions[:,2].max():.3f}]")
    print(f"     夹爪范围: [{actions[:,7].min():.3f},{actions[:,7].max():.3f}]")
    return len(frames)


def collect_loop(robot, camera, tf, args, state):
    dt = 1.0 / args.freq
    while not state["quit"]:
        t0 = time.monotonic()
        if state["recording"]:
            pose = get_end_pose(tf)
            gripper = get_gripper(robot)
            action = np.append(pose, gripper)
            js = robot.get_joint_states()
            joint_pos = np.array([s["motor_position"] for s in js["states"]], dtype=np.float32)
            images = [get_image(camera, cam, args.img_w, args.img_h) for cam in args.cameras]
            with state["lock"]:
                state["frames"].append({
                    "action": action,
                    "state": np.concatenate([pose, [gripper]]),
                    "joint_positions": joint_pos,
                    "images": images,
                })
                n = len(state["frames"])
            if n % 50 == 0:
                print(f"     🔴 {n} 帧 | pos=({pose[0]:.3f},{pose[1]:.3f},{pose[2]:.3f}) 夹爪={gripper:.3f}")
        wait = dt - (time.monotonic() - t0)
        if wait > 0:
            time.sleep(wait)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="data/cartesian_grasp_v3")
    parser.add_argument("--cameras", nargs="+", default=["head_color", "hand_left"])
    parser.add_argument("--freq", type=float, default=10.0)
    parser.add_argument("--img-w", type=int, default=320)
    parser.add_argument("--img-h", type=int, default=240)
    parser.add_argument("--home-pose", nargs=7, type=float, default=DEFAULT_HOME_POSE.tolist())
    parser.add_argument("--home-gripper", type=float, default=DEFAULT_HOME_GRIPPER)
    parser.add_argument("--home-duration", type=float, default=3.0)
    parser.add_argument("--home-retry-duration", type=float, default=1.2)
    parser.add_argument("--home-pos-tol", type=float, default=0.01)
    parser.add_argument("--home-max-retry", type=int, default=4)
    args = parser.parse_args()

    home_pose = np.array(args.home_pose, dtype=np.float32)
    home_pose[3:7] = normalize_quat(home_pose[3:7])

    os.makedirs(args.output, exist_ok=True)
    ep_idx = len([d for d in os.listdir(args.output) if d.startswith("episode_")])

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
    except Exception:
        pass

    pose = get_end_pose(tf)
    print(f"当前末端位姿: pos=({pose[0]:.3f},{pose[1]:.3f},{pose[2]:.3f})")
    print(f'''
=======================================================
  G2 末端位姿数据采集 V2
=======================================================
  输出: {args.output}
  已有: {ep_idx} 个 episode
  动作空间: 末端xyz+四元数+夹爪 = 8维
  相机: {args.cameras}
  频率: {args.freq} Hz

  [Enter] 回 home 并张开夹爪
  [C] 开始录制
  [S] 停止并保存
  [Q] 退出
=======================================================
''')

    state = {"recording": False, "frames": [], "quit": False, "lock": threading.Lock()}
    threading.Thread(target=collect_loop, args=(robot, camera, tf, args, state), daemon=True).start()

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    total_steps = 0
    try:
        tty.setraw(fd)
        while True:
            if select.select([sys.stdin], [], [], 0.05)[0]:
                key = sys.stdin.read(1)
                if key.lower() == "c" and not state["recording"]:
                    with state["lock"]:
                        state["frames"] = []
                    state["recording"] = True
                    print(f"\n  🔴 Episode {ep_idx} 录制开始! (按S停止)")
                elif key.lower() == "s" and state["recording"]:
                    state["recording"] = False
                    with state["lock"]:
                        frames = list(state["frames"])
                    if len(frames) < 5:
                        print(f"\n  ⚠️ 只有{len(frames)}帧，太少了，丢弃。")
                    else:
                        total_steps += save_episode(args.output, ep_idx, frames, args.cameras, args.freq)
                        ep_idx += 1
                        print("  已保存。按 Enter 回 home，或按 C 开始下一条。")
                elif key.lower() == "q":
                    break
                elif key in ("\r", "\n") and not state["recording"]:
                    move_to_home(robot, tf, home_pose, args.home_gripper, args.home_duration, args.home_retry_duration, args.home_pos_tol, args.home_max_retry)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    state["quit"] = True
    print(f"\n采集结束. 共 {ep_idx} 个 episode, {total_steps} 步")
    try:
        agibot_gdk.gdk_release()
    except Exception:
        pass


if __name__ == "__main__":
    main()
