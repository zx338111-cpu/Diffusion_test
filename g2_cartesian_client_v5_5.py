#!/usr/bin/env python3
import sys
import time
import pickle
import argparse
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


def set_left_gripper(robot, value, target_type=DEFAULT_LEFT_TOOL_TYPE):
    value = float(np.clip(value, 0.0, 1.0))
    js = agibot_gdk.JointStates()
    js.group = "left_tool"
    js.target_type = target_type

    state = agibot_gdk.JointState()
    state.position = value

    js.states = [state]
    js.nums = len(js.states)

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

    cur_pos = cur[:3].tolist()
    cur_q = cur[3:7].tolist()
    right_pos = right[:3].tolist()
    right_q = right[3:7].tolist()

    tgt_pos = target_pose[:3].tolist()
    tgt_q = target_pose[3:7].tolist()

    steps = max(1, int(duration * rate_hz))
    period = 1.0 / rate_hz
    next_t = time.monotonic()
    ok_count = 0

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
            ok_count += 1
        except Exception as e:
            print(f"\n  末端控制失败: {e}")

        next_t += period
        wait = next_t - time.monotonic()
        if wait > 0:
            time.sleep(wait)

    grip_res = set_left_gripper(robot, gripper_val)
    return ok_count == steps, grip_res


def pose_pos_error(cur_pose, tgt_pose):
    return float(np.linalg.norm(cur_pose[:3] - tgt_pose[:3]))


def move_to_home(robot, tf, home_pose, home_gripper,
                 first_duration=3.0, retry_duration=1.2, pos_tol=0.01, max_retry=4):
    start = get_end_pose(tf)
    print("\n[G2] 先回到待机位...")
    print(f"[G2] 当前位姿: pos=({start[0]:.3f},{start[1]:.3f},{start[2]:.3f})")
    print(f"[G2] 目标待机位: pos=({home_pose[0]:.3f},{home_pose[1]:.3f},{home_pose[2]:.3f})")

    arm_ok = False
    grip_res = None
    for k in range(max_retry):
        duration = first_duration if k == 0 else retry_duration
        arm_ok, grip_res = servo_move(robot, tf, home_pose, home_gripper, duration=duration, rate_hz=50, lifetime=0.2)
        time.sleep(0.8)

        cur = get_end_pose(tf)
        err = pose_pos_error(cur, home_pose)
        print(f"[G2] 回家修正#{k+1}: pos=({cur[0]:.3f},{cur[1]:.3f},{cur[2]:.3f}) err={err:.3f}m arm_ok={arm_ok} grip_res={grip_res}")
        if err <= pos_tol:
            print("[G2] 待机位已对齐")
            return True, cur, err

    cur = get_end_pose(tf)
    err = pose_pos_error(cur, home_pose)
    print("[G2] 警告：待机位仍未完全对齐")
    return False, cur, err


def reset_policy(sock):
    try:
        sock.send(pickle.dumps({"command": "reset"}))
        resp = pickle.loads(sock.recv())
        if resp.get("status") == "ok":
            print("[G2] 已通知 4080 重置策略历史")
            return True
        print(f"[G2] reset 返回异常: {resp}")
        return False
    except Exception as e:
        print(f"[G2] reset 失败: {e}")
        return False


def execute_post_grasp_sequence(
    robot, tf, home_pose, home_gripper,
    lift_height=0.10, hold_time=0.40, lift_duration=1.2,
    place_drop=0.10, place_duration=1.0, place_hold=0.30,
    return_home=True, home_duration=2.5, home_retry_duration=1.0,
    home_pos_tol=0.01, home_max_retry=3
):
    cur = get_end_pose(tf).astype(np.float32)
    time.sleep(max(0.0, hold_time))

    lift_pose = cur.copy()
    lift_pose[2] = float(lift_pose[2] + lift_height)
    print(f"[G2] 触发 post-grasp 抬升: 当前z={cur[2]:.3f} -> 目标z={lift_pose[2]:.3f}")
    arm_ok, grip_res = servo_move(robot, tf, lift_pose, 1.0, duration=lift_duration, rate_hz=50, lifetime=0.2)
    time.sleep(0.2)
    cur2 = get_end_pose(tf)
    print(f"[G2] 抬升完成: pos=({cur2[0]:.3f},{cur2[1]:.3f},{cur2[2]:.3f}) arm_ok={arm_ok} grip_res={grip_res}")

    place_pose = cur2.copy()
    place_pose[2] = float(max(0.0, place_pose[2] - place_drop))
    print(f"[G2] 开始放下: 当前z={cur2[2]:.3f} -> 目标z={place_pose[2]:.3f}")
    arm_ok2, grip_res2 = servo_move(robot, tf, place_pose, 1.0, duration=place_duration, rate_hz=50, lifetime=0.2)
    time.sleep(max(0.0, place_hold))
    cur3 = get_end_pose(tf)
    print(f"[G2] 放下完成: pos=({cur3[0]:.3f},{cur3[1]:.3f},{cur3[2]:.3f}) arm_ok={arm_ok2} grip_res={grip_res2}")

    print("[G2] 打开夹爪...")
    open_res = set_left_gripper(robot, 0.0)
    time.sleep(0.6)
    print(f"[G2] 打开夹爪结果: {open_res}")

    if return_home:
        print("[G2] 放下后回待机位...")
        move_to_home(robot, tf, home_pose, home_gripper,
                     first_duration=home_duration,
                     retry_duration=home_retry_duration,
                     pos_tol=home_pos_tol,
                     max_retry=home_max_retry)


def build_obs(robot, camera, tf, cameras, img_w, img_h):
    cur_pose = get_end_pose(tf)
    gripper = 0.0
    try:
        es = robot.get_end_state()
        states = es.get("left_end_state", {}).get("end_states", [])
        if states:
            gripper = float(np.clip(states[0].get("position", 0.0), 0.0, 1.0))
    except Exception:
        pass
    end_pose_obs = np.append(cur_pose, gripper)

    js = robot.get_joint_states()
    all_pos = np.array([s["motor_position"] for s in js["states"]], dtype=np.float32)

    obs = {"end_pose": end_pose_obs, "joint_positions": all_pos, "images": {}}

    for i, cn in enumerate(cameras):
        img = get_image(camera, cn, img_w, img_h)
        if img is not None and HAS_CV2:
            _, enc = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
            obs["images"][f"camera_{i}"] = enc.tobytes()
        else:
            obs["images"][f"camera_{i}"] = np.zeros((img_h, img_w, 3), dtype=np.uint8).tobytes()
    return obs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cameras", nargs="+", default=["head_color", "hand_left"])
    parser.add_argument("--img-w", type=int, default=320)
    parser.add_argument("--img-h", type=int, default=240)
    parser.add_argument("--policy-ip", default="10.42.1.200")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--step-duration", type=float, default=0.5)
    parser.add_argument("--max-duration", type=float, default=60.0)

    parser.add_argument("--home-duration", type=float, default=3.0)
    parser.add_argument("--home-retry-duration", type=float, default=1.2)
    parser.add_argument("--home-pos-tol", type=float, default=0.01)
    parser.add_argument("--home-max-retry", type=int, default=4)
    parser.add_argument("--abort-if-home-failed", action="store_true")

    parser.add_argument("--home-pose", nargs=7, type=float, default=DEFAULT_HOME_POSE.tolist(),
                        metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"))
    parser.add_argument("--home-gripper", type=float, default=DEFAULT_HOME_GRIPPER)
    parser.add_argument("--skip-home", action="store_true")
    parser.add_argument("--skip-reset", action="store_true")

    parser.add_argument("--gripper-threshold", type=float, default=0.45)
    parser.add_argument("--gripper-close-votes", type=int, default=2)
    parser.add_argument("--disable-gripper-latch", action="store_true")

    parser.add_argument("--post-grasp-lift", type=float, default=0.10)
    parser.add_argument("--post-grasp-hold", type=float, default=0.40)
    parser.add_argument("--post-grasp-duration", type=float, default=1.2)
    parser.add_argument("--disable-post-grasp-lift", action="store_true")

    parser.add_argument("--place-drop", type=float, default=0.10)
    parser.add_argument("--place-duration", type=float, default=1.0)
    parser.add_argument("--place-hold", type=float, default=0.30)
    parser.add_argument("--disable-return-home", action="store_true")

    parser.add_argument("--x-bias", type=float, default=0.025)
    parser.add_argument("--y-bias", type=float, default=0.0)
    parser.add_argument("--x-bias-start", type=float, default=0.55)
    parser.add_argument("--force-close-x", type=float, default=0.66)
    parser.add_argument("--force-close-z", type=float, default=0.77)
    parser.add_argument("--enable-force-close", action="store_true")

    args = parser.parse_args()

    home_pose = np.array(args.home_pose, dtype=np.float32)
    home_pose[3:7] = normalize_quat(home_pose[3:7])

    print("[G2] 初始化...")
    agibot_gdk.gdk_init()
    time.sleep(0.5)
    robot = agibot_gdk.Robot()
    time.sleep(1.0)
    camera = agibot_gdk.Camera()
    time.sleep(2.0)
    tf = agibot_gdk.TF()
    time.sleep(1.0)
    print("[G2] 初始化完成!")

    try:
        robot.move_head_joint([0.0, 0.0, 0.3], [0.2, 0.2, 0.2])
        time.sleep(1.5)
    except Exception as e:
        print(f"[G2] 低头失败: {e}")

    pose = get_end_pose(tf)
    print(f"[G2] 当前末端: pos=({pose[0]:.3f},{pose[1]:.3f},{pose[2]:.3f})")

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.connect(f"tcp://{args.policy_ip}:{args.port}")
    sock.setsockopt(zmq.RCVTIMEO, 10000)
    sock.setsockopt(zmq.SNDTIMEO, 3000)

    if not args.skip_home:
        home_ok, home_cur, home_err = move_to_home(
            robot, tf, home_pose, args.home_gripper,
            first_duration=args.home_duration,
            retry_duration=args.home_retry_duration,
            pos_tol=args.home_pos_tol,
            max_retry=args.home_max_retry
        )
        if args.abort_if_home_failed and (not home_ok):
            print(f"[G2] 待机位误差仍为 {home_err:.3f}m，按要求退出。")
            sock.close()
            ctx.term()
            try:
                agibot_gdk.gdk_release()
            except Exception:
                pass
            return

    if not args.skip_reset:
        reset_policy(sock)

    print("\n[G2 末端位姿推理客户端 V5.5]")
    print(f"  连接: tcp://{args.policy_ip}:{args.port}")
    print(f"  每步时长: {args.step_duration}s")
    print(f"  总时长: {args.max_duration}s")
    print(f"  待机位: {home_pose.round(4).tolist()}")
    print(f"  夹爪类型: {DEFAULT_LEFT_TOOL_TYPE}")
    print(f"  夹爪阈值: {args.gripper_threshold:.2f}")
    print(f"  关闭命中次数: {args.gripper_close_votes}")
    print(f"  启用锁闭: {not args.disable_gripper_latch}")
    print(f"  抓后抬升: {not args.disable_post_grasp_lift}")
    print(f"  抓后放下并回家: {not args.disable_return_home}")
    print(f"  post-grasp 抬升: +{args.post_grasp_lift:.3f}m, hold={args.post_grasp_hold:.2f}s, duration={args.post_grasp_duration:.2f}s")
    print(f"  放下高度: -{args.place_drop:.3f}m, 放下时长={args.place_duration:.2f}s, 放下停顿={args.place_hold:.2f}s")
    print(f"  x前伸补偿: {args.x_bias:.3f}m, y横向补偿: {args.y_bias:.3f}m, 生效阈值x>{args.x_bias_start:.2f}")
    print(f"  启用抓取区强制闭合: {args.enable_force_close}")
    print(f"  强制闭合阈值: x>{args.force_close_x:.2f}, z<{args.force_close_z:.2f}")
    print("  ⚠️ 准备好急停按钮!\n")

    t_start = time.monotonic()
    total_steps = 0
    infer_rounds = 0
    action_queue = []
    action_idx = 0
    gripper_latched = False
    close_votes = 0
    post_grasp_done = False

    try:
        while True:
            elapsed = time.monotonic() - t_start
            if elapsed > args.max_duration:
                print(f"\n  ⏱ {args.max_duration}s")
                break

            if action_idx >= len(action_queue):
                obs = build_obs(robot, camera, tf, args.cameras, args.img_w, args.img_h)
                try:
                    sock.send(pickle.dumps(obs))
                    resp = pickle.loads(sock.recv())
                except zmq.Again:
                    print("\n  超时...")
                    continue
                except Exception as e:
                    print(f"\n  通信错误: {e}")
                    continue

                if resp.get("status") != "ok" or not resp.get("actions"):
                    print(f"\n  返回异常: {resp}")
                    continue

                action_queue = [np.array(a, dtype=np.float32) for a in resp["actions"]]
                action_idx = 0
                infer_rounds += 1
                raw = np.array(resp["actions"], dtype=np.float32)
                print(f"\n  [推理#{infer_rounds}] pos范围[{raw[:, :3].min():.3f},{raw[:, :3].max():.3f}] 夹爪raw[{raw[:, 7].min():.3f},{raw[:, 7].max():.3f}]")

            target = action_queue[action_idx]
            if len(target) < 8:
                print(f"\n  动作维度异常: len={len(target)}")
                action_idx += 1
                continue

            target = target.copy()
            target[3:7] = normalize_quat(target[3:7])

            x_bias_applied = 0.0
            y_bias_applied = 0.0
            if target[0] > args.x_bias_start:
                target[0] += args.x_bias
                target[1] += args.y_bias
                x_bias_applied = args.x_bias
                y_bias_applied = args.y_bias

            gripper_raw = float(target[7])
            force_close = bool(
                args.enable_force_close
                and target[0] > args.force_close_x
                and target[2] < args.force_close_z
            )

            if args.disable_gripper_latch:
                gripper_val = float(np.clip(gripper_raw, 0.0, 1.0))
            else:
                if gripper_latched:
                    gripper_val = 1.0
                else:
                    if force_close:
                        gripper_latched = True
                        gripper_val = 1.0
                    else:
                        if gripper_raw >= args.gripper_threshold:
                            close_votes += 1
                        else:
                            close_votes = 0
                        if close_votes >= args.gripper_close_votes:
                            gripper_latched = True
                            gripper_val = 1.0
                        else:
                            gripper_val = 0.0

            arm_ok, grip_res = servo_move(robot, tf, target, gripper_val,
                                          duration=args.step_duration, rate_hz=50, lifetime=0.2)

            action_idx += 1
            total_steps += 1

            cur = get_end_pose(tf)
            print(
                f"  [{elapsed:.1f}s] 步={total_steps} "
                f"pos=({cur[0]:.3f},{cur[1]:.3f},{cur[2]:.3f}) "
                f"夹爪raw={gripper_raw:.2f} bin={gripper_val:.0f} "
                f"latched={gripper_latched} votes={close_votes} "
                f"x_bias={x_bias_applied:.3f} y_bias={y_bias_applied:.3f} force_close={force_close} "
                f"arm_ok={arm_ok} grip_res={grip_res}"
            )

            if gripper_latched and (not post_grasp_done) and (not args.disable_post_grasp_lift):
                post_grasp_done = True
                execute_post_grasp_sequence(
                    robot, tf, home_pose, args.home_gripper,
                    lift_height=args.post_grasp_lift,
                    hold_time=args.post_grasp_hold,
                    lift_duration=args.post_grasp_duration,
                    place_drop=args.place_drop,
                    place_duration=args.place_duration,
                    place_hold=args.place_hold,
                    return_home=(not args.disable_return_home),
                    home_duration=args.home_duration,
                    home_retry_duration=args.home_retry_duration,
                    home_pos_tol=args.home_pos_tol,
                    home_max_retry=args.home_max_retry
                )
                print("[G2] 已完成抓起 -> 放下 -> 回待机位。")
                break

    except KeyboardInterrupt:
        print("\n\n  中断!")
    finally:
        sock.close()
        ctx.term()
        try:
            agibot_gdk.gdk_release()
        except Exception:
            pass
        print(f"\n  结束: {total_steps}步, {infer_rounds}次推理")


if __name__ == "__main__":
    main()
