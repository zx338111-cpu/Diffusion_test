#!/usr/bin/env python3
"""
sort_run.py — 物品分类整理场景主入口（完整部署）

流程：
  1. 初始化 GDK（Robot + Camera + TF）
  2. 头部低头 → 视觉识别桌面物品列表
  3. 对每个物品：
     a. 更新语言指令（π0 prompt = 颜色对应指令）
     b. π0 推理循环（50Hz action chunk）驱动机器人抓取
     c. π0 推理循环驱动机器人放入对应容器
  4. 循环直到桌面清空

两种运行模式：
  --mode pi0   : π0 端到端（需要推理服务器在线）
  --mode rule  : 规则层（servo_move，无需模型，用于快速验证抓放流程）

用法：
  # 规则层验证（无需模型）
  python3 sort_run.py --mode rule

  # π0 端到端
  python3 sort_run.py --mode pi0 --server 192.168.1.100:8000
"""

import argparse
import sys
import time
import numpy as np

try:
    import agibot_gdk
except ImportError:
    print("❌ 未找到 agibot_gdk"); sys.exit(1)

from sort_config  import (
    BIN_POSITIONS, GRASP_ARM,
    HEAD_LOOK_DOWN, HEAD_LOOK_FORWARD, HEAD_VEL,
    FRAME_PERIOD, CONTROL_HZ,
    ALL_ARM_JOINTS, LANG_TEMPLATES,
    PI0_ACTION_DIM, PI0_ACTION_HORIZON, PI0_IMAGE_SIZE,
)
from sort_vision  import ObjectDetector
from sort_arm     import ArmController


# ════════════════════════════════════════════════════════════
#  π0 策略接口层（对齐 g2_policy.py）
# ════════════════════════════════════════════════════════════

class SortPolicyClient:
    """
    连接 π0 WebSocket 推理服务器。
    输入：{state, images, prompt}
    输出：action_chunk (50, 15)  → [14 arm + 1 gripper]
    """

    def __init__(self, host: str, port: int):
        try:
            from openpi_client import websocket_client_policy as wcp
            import einops
            self._client = wcp.WebsocketClientPolicy(host=host, port=port)
            self._einops  = einops
            meta = self._client.get_server_metadata()
            print(f"[Policy] ✅ 已连接 {host}:{port}  metadata={meta}")
        except Exception as e:
            print(f"[Policy] ❌ 连接失败: {e}")
            raise

    def infer(self, qpos: np.ndarray, images: dict, prompt: str) -> np.ndarray:
        """
        发起一次推理，返回 action_chunk (H, 15) float32。
        images keys: head_color / hand_left_color / hand_right_color
        """
        import cv2

        def cvt(img):
            """(H,W,3) uint8 BGR → (H,W,3) uint8 RGB，resize 224"""
            if img is None:
                return np.zeros((PI0_IMAGE_SIZE, PI0_IMAGE_SIZE, 3), np.uint8)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return cv2.resize(rgb, (PI0_IMAGE_SIZE, PI0_IMAGE_SIZE))

        base_img = cvt(images.get("head_color"))

        model_input = {
            "state": qpos.astype(np.float32),
            "image": {
                "base_0_rgb":       base_img,
                "left_wrist_0_rgb": cvt(images.get("hand_left_color")),
                "right_wrist_0_rgb":cvt(images.get("hand_right_color")),
            },
            "image_mask": {
                "base_0_rgb":        np.True_,
                "left_wrist_0_rgb":  np.True_,
                "right_wrist_0_rgb": np.True_,
            },
            "prompt": prompt,
        }

        raw = self._client.infer(model_input)
        actions = np.asarray(raw["actions"], dtype=np.float32)  # (H, 18+)
        return actions[:, :15]   # 取前 15 维 [14 arm + 1 gripper]


# ════════════════════════════════════════════════════════════
#  单次抓放：π0 端到端驱动
# ════════════════════════════════════════════════════════════

def run_pi0_sort_one(
    obj: dict,
    robot,
    camera,
    arm_ctrl: ArmController,
    policy: SortPolicyClient,
    max_steps: int = 300,
    action_horizon: int = 25,
):
    """
    对单个物品执行 π0 端到端抓放。
    obj: {'color', 'bin', 'prompt', 'pos_base', ...}
    """
    prompt = obj["prompt"]
    bin_id = obj["bin"]
    print(f"\n[Run/π0] 物品={obj['color']}  容器={bin_id}")
    print(f"[Run/π0] prompt: {prompt}")

    # action chunk broker：每次推理执行 action_horizon 步
    action_queue = []
    step = 0
    next_t = time.monotonic()

    while step < max_steps:
        # ── 读取状态 ──
        qpos = arm_ctrl.get_qpos()                             # (14,)
        from sort_vision import decode_bgr
        imgs = {}
        for ct, key in [
            (agibot_gdk.CameraType.kHeadColor,      "head_color"),
            (agibot_gdk.CameraType.kHandLeftColor,  "hand_left_color"),
            (agibot_gdk.CameraType.kHandRightColor, "hand_right_color"),
        ]:
            try:
                raw = camera.get_latest_image(ct, 200.0)
                imgs[key] = decode_bgr(raw)
            except Exception:
                imgs[key] = None

        # ── 补充 action chunk ──
        if not action_queue:
            t0      = time.time()
            chunk   = policy.infer(qpos, imgs, prompt)   # (H, 15)
            latency = (time.time() - t0) * 1000
            action_queue = list(chunk[:action_horizon])
            if step % 50 == 0:
                print(f"  step={step:4d}  推理={latency:.0f}ms  "
                      f"arm={chunk[0,:7].round(3)}")

        # ── 执行一步 ──
        action = action_queue.pop(0)
        arm_positions  = action[:14]
        gripper_target = float(np.clip(action[14], 0.0, 1.0))

        arm_ctrl.joint_control(arm_positions)
        arm_ctrl.set_gripper(right=gripper_target)

        step += 1

        # ── 定频 50Hz ──
        next_t += FRAME_PERIOD
        wait = next_t - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        else:
            next_t = time.monotonic()

    print(f"[Run/π0] ✅ 完成，共 {step} 步")


# ════════════════════════════════════════════════════════════
#  单次抓放：规则层驱动（无模型，用于验证流程）
# ════════════════════════════════════════════════════════════

def run_rule_sort_one(obj: dict, arm_ctrl: ArmController):
    """
    用规则层（servo_move）验证完整抓放流程。
    不需要 π0 推理服务器。
    """
    if not arm_ctrl.ensure_servo_mode():
        print("[Rule] ❌ 无法进入伺服模式")
        return

    print(f"\n[Rule] 物品={obj['color']}  容器={obj['bin']}")

    # 抓取
    arm_ctrl.pick_object(obj["pos_base"], arm=GRASP_ARM)

    # 放置
    bin_cfg = BIN_POSITIONS[obj["bin"]]
    arm_ctrl.place_object(bin_cfg["pos"], bin_cfg["quat"], arm=GRASP_ARM)

    print(f"[Rule] ✅ 完成")


# ════════════════════════════════════════════════════════════
#  主循环
# ════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode",    choices=["pi0", "rule"], default="rule",
                    help="pi0=端到端推理  rule=规则层验证（无需模型）")
    ap.add_argument("--server",  default="0.0.0.0:8000",
                    help="π0 推理服务器 IP:PORT（仅 pi0 模式）")
    ap.add_argument("--rounds",  type=int, default=10,
                    help="最多处理物品数量")
    ap.add_argument("--max_steps", type=int, default=300,
                    help="每次抓放最大步数（pi0 模式）")
    ap.add_argument("--horizon", type=int, default=25,
                    help="action chunk 执行步数（pi0 模式）")
    args = ap.parse_args()

    print("=" * 62)
    print(f"  G2 物品分类整理  模式={args.mode}")
    print("=" * 62)

    # ── 初始化 GDK ──
    assert agibot_gdk.gdk_init() == agibot_gdk.GDKRes.kSuccess
    robot  = agibot_gdk.Robot()
    camera = agibot_gdk.Camera()
    tf     = agibot_gdk.TF()
    time.sleep(2.0)
    print("✅ GDK 就绪")

    arm_ctrl = ArmController(robot, tf)
    detector = ObjectDetector(camera, tf)

    # 检查手臂状态
    if not arm_ctrl.check_errors():
        print("❌ 手臂有错误，请先排查")
        agibot_gdk.gdk_release()
        sys.exit(1)

    # π0 策略客户端（仅 pi0 模式需要）
    policy = None
    if args.mode == "pi0":
        host, port = args.server.rsplit(":", 1)
        policy = SortPolicyClient(host, int(port))

    print(f"\n📋 场景说明：")
    print(f"   桌面摆放红/蓝/绿/黄色物品各若干个")
    print(f"   左侧容器 = 红色/绿色物品")
    print(f"   右侧容器 = 蓝色/黄色物品")
    print(f"   机器人将依次识别并分类放入对应容器\n")

    try:
        for round_i in range(args.rounds):
            print(f"\n{'─'*62}")
            print(f"  第 {round_i+1}/{args.rounds} 轮  请确认桌面物品已摆放")
            input("  按 Enter 开始检测... (q+Enter 退出) > ").strip()

            # 1. 低头检测
            robot.move_head_joint(HEAD_LOOK_DOWN, HEAD_VEL)
            time.sleep(0.8)

            objects = detector.detect_all(max_objects=6)

            # 抬头
            robot.move_head_joint(HEAD_LOOK_FORWARD, HEAD_VEL)

            if not objects:
                print("  ✅ 桌面无物品，任务完成！")
                break

            print(f"\n  检测到 {len(objects)} 个物品:")
            for i, o in enumerate(objects):
                print(f"    [{i+1}] {o['color']:8s} → {o['bin']:5s}  "
                      f"pos=({o['pos_base'][0]:.2f},{o['pos_base'][1]:.2f},"
                      f"{o['pos_base'][2]:.2f})")

            # 2. 逐一抓放
            for obj in objects:
                if args.mode == "pi0":
                    run_pi0_sort_one(obj, robot, camera, arm_ctrl, policy,
                                     max_steps=args.max_steps,
                                     action_horizon=args.horizon)
                else:
                    run_rule_sort_one(obj, arm_ctrl)

    except KeyboardInterrupt:
        print("\n⚠️  用户中断")
    finally:
        # 发送停止（关节原地保持）
        qpos = arm_ctrl.get_qpos()
        arm_ctrl.joint_control(qpos, velocity=0.05)
        camera.close_camera()
        agibot_gdk.gdk_release()
        print("\n✅ GDK 资源已释放")


if __name__ == "__main__":
    main()
