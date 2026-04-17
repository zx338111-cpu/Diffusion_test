#!/usr/bin/env python3
"""G2 推理客户端 v6 — 低频稳定版，匹配GDK执行节奏"""

import sys, time, pickle, argparse
import numpy as np
import agibot_gdk

try:
    import zmq
except ImportError:
    sys.exit("pip install pyzmq")
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

LEFT_ARM_JOINTS = [
    "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
    "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
]
SAFE_LIMITS = {
    "idx21_arm_l_joint1": (-2.97, 2.97),
    "idx22_arm_l_joint2": (-1.96, 1.96),
    "idx23_arm_l_joint3": (-2.97, 2.97),
    "idx24_arm_l_joint4": (-2.39, 0.91),
    "idx25_arm_l_joint5": (-2.97, 2.97),
    "idx26_arm_l_joint6": (-0.91, 0.91),
    "idx27_arm_l_joint7": (-1.43, 1.43),
}
CAMERA_TYPE_MAP = {
    "head_color": agibot_gdk.CameraType.kHeadColor,
    "hand_left":  agibot_gdk.CameraType.kHandLeftColor,
}

def clip_action(action7):
    return [float(np.clip(action7[i], *SAFE_LIMITS[n]))
            for i, n in enumerate(LEFT_ARM_JOINTS)]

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

def send_joint_cmd(robot, positions, life_time=1.0, velocity=0.5):
    req = agibot_gdk.JointControlReq()
    req.life_time = life_time
    req.joint_names = LEFT_ARM_JOINTS
    req.joint_positions = positions
    req.joint_velocities = [velocity]
    try:
        robot.joint_control_request(req)
        return True
    except Exception as e:
        print(f"\n  指令失败: {e}")
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cameras", nargs="+", default=["head_color", "hand_left"])
    parser.add_argument("--img-w", type=int, default=320)
    parser.add_argument("--img-h", type=int, default=240)
    parser.add_argument("--policy-ip", default="10.42.1.200")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--cmd-interval", type=float, default=0.6,
                        help="发送指令间隔(s)，必须 > GDK执行时间")
    parser.add_argument("--velocity", type=float, default=0.5)
    parser.add_argument("--max-duration", type=float, default=120.0)
    args = parser.parse_args()

    print("[G2] 初始化...")
    agibot_gdk.gdk_init(); time.sleep(0.5)
    robot = agibot_gdk.Robot(); time.sleep(1.0)
    camera = agibot_gdk.Camera(); time.sleep(2.0)
    print("[G2] 初始化完成!")

    js = robot.get_joint_states()
    cur = {s['name']: s['motor_position'] for s in js['states']}
    cur_pos = np.array([cur[j] for j in LEFT_ARM_JOINTS])
    print(f"当前左臂: {cur_pos.round(3)}")

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.connect(f"tcp://{args.policy_ip}:{args.port}")
    sock.setsockopt(zmq.RCVTIMEO, 10000)

    print(f"\n[G2 推理 v6 — 低频稳定版]")
    print(f"  指令间隔: {args.cmd_interval}s ({1/args.cmd_interval:.1f}Hz)")
    print(f"  速度: {args.velocity} rad/s")
    print(f"  时长: {args.max_duration}s")
    print(f"  ⚠️ 准备好急停按钮!\n")

    t_start = time.monotonic()
    total_steps = 0
    infer_rounds = 0
    action_queue = []
    action_idx = 0

    try:
        while True:
            t0 = time.monotonic()
            elapsed = t0 - t_start
            if elapsed > args.max_duration:
                print(f"\n  ⏱ {args.max_duration}s")
                break

            # 需要新动作序列?
            if action_idx >= len(action_queue):
                js = robot.get_joint_states()
                all_pos = np.array([s["motor_position"] for s in js["states"]])

                obs = {"timestamp": time.time(),
                       "joint_positions": all_pos, "images": {}}
                for i, cn in enumerate(args.cameras):
                    img = get_image(camera, cn, args.img_w, args.img_h)
                    if img is not None and HAS_CV2:
                        _, enc = cv2.imencode(".jpg", img[:,:,::-1],
                                              [cv2.IMWRITE_JPEG_QUALITY, 80])
                        obs["images"][f"camera_{i}"] = enc.tobytes()
                    else:
                        obs["images"][f"camera_{i}"] = np.zeros(
                            (args.img_h, args.img_w, 3), dtype=np.uint8).tobytes()

                try:
                    sock.send(pickle.dumps(obs))
                    resp = pickle.loads(sock.recv())
                except zmq.Again:
                    print("\n  超时..."); continue
                except Exception as e:
                    print(f"\n  错误: {e}"); continue

                if resp.get("status") != "ok" or not resp.get("actions"):
                    continue

                action_queue = [np.array(a) for a in resp["actions"]]
                action_idx = 0
                infer_rounds += 1
                raw = np.array(resp["actions"])
                print(f"\n  [推理#{infer_rounds}] "
                      f"动作范围:[{raw[:,:7].min():.3f},{raw[:,:7].max():.3f}]")

            # 执行当前步
            target = action_queue[action_idx]
            safe_pos = clip_action(target[:7])

            # 检查与当前位置的差距
            js2 = robot.get_joint_states()
            cur_now = np.array([s["motor_position"] for s in js2["states"]])[8:15]
            max_delta = np.abs(np.array(safe_pos) - cur_now).max()

            ok = send_joint_cmd(robot, safe_pos,
                                life_time=1.0,
                                velocity=args.velocity)

            # 夹爪
            if len(target) > 7:
                try:
                    robot.move_ee_pos({
                        "left_ee_state": {
                            "joint_position": float(np.clip(target[7], 0, 1))
                        }
                    })
                except: pass

            action_idx += 1
            total_steps += 1

            g = target[7] if len(target) > 7 else 0
            print(f"  [{elapsed:.1f}s] 步={total_steps} "
                  f"推理={infer_rounds} 夹爪={g:.2f} "
                  f"Δmax={max_delta:.3f}rad ok={ok}")

            # 等待 GDK 执行完成再发下一条
            wait = args.cmd_interval - (time.monotonic() - t0)
            if wait > 0:
                time.sleep(wait)

    except KeyboardInterrupt:
        print("\n\n  中断!")
    finally:
        sock.close(); ctx.term()
        try: agibot_gdk.gdk_release()
        except: pass
        el = time.monotonic() - t_start
        print(f"\n  结束: {total_steps}步, {infer_rounds}次推理")

if __name__ == "__main__":
    main()
