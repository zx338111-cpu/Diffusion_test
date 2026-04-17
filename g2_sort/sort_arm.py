#!/usr/bin/env python3
"""
sort_arm.py — 手臂 + 夹爪控制模块

完全对齐 g2_fetch_bottle.py ArmController 的 API 风格：
  - servo_move()           : 50Hz 插值伺服，不会阶跃
  - set_gripper()          : omnipicker 夹爪 [0,1]
  - ensure_servo_mode()    : 检查 mode=1/5
  - get_current_pose()     : 通过 TF 读末端位姿

π0 策略层（g2_sort_policy.py）会调用：
  - joint_control()        : 发送 π0 输出的 14 维关节角
  这与 servo_move() 是两种控制模式，不能混用。
  采集数据用 joint_control（关节空间）；
  部署后 π0 输出也是关节空间。
"""

import math
import time
from typing import List, Tuple, Optional

import numpy as np

try:
    import agibot_gdk
except ImportError:
    agibot_gdk = None

from sort_config import (
    ARM_L_JOINTS, ARM_R_JOINTS, ALL_ARM_JOINTS,
    JOINT_LIMITS, clamp_joints,
    CONTROL_HZ, FRAME_PERIOD,
    SERVO_HZ, SERVO_LIFETIME,
    JOINT_VEL, JOINT_LIFETIME,
    GRIPPER_OPEN, GRIPPER_CLOSE,
    LEFT_EE_FRAME, RIGHT_EE_FRAME,
)


# ════════════════════════════════════════════════════════════
#  数学工具（来自 g2_fetch_bottle.py）
# ════════════════════════════════════════════════════════════

def _lerp3(a, b, t):
    return [a[i] + (b[i] - a[i]) * t for i in range(3)]

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))

def _quat_norm(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n < 1e-12:
        return [0., 0., 0., 1.]
    return [x/n, y/n, z/n, w/n]

def _quat_slerp(q0, q1, t):
    q0 = _quat_norm(q0)
    q1 = list(_quat_norm(q1))
    dot = sum(a*b for a, b in zip(q0, q1))
    if dot < 0.:
        q1 = [-x for x in q1]
        dot = -dot
    dot = _clamp(dot, -1., 1.)
    if dot > 0.9995:
        return _quat_norm([q0[i] + t*(q1[i]-q0[i]) for i in range(4)])
    theta0 = math.acos(dot)
    sin0   = math.sin(theta0)
    theta  = theta0 * t
    sinT   = math.sin(theta)
    s0 = math.cos(theta) - dot * sinT / sin0
    s1 = sinT / sin0
    return _quat_norm([s0*q0[i] + s1*q1[i] for i in range(4)])

def _sleep_to_rate(next_t: float, period: float) -> float:
    now = time.monotonic()
    if next_t > now:
        time.sleep(next_t - now)
    return next_t + period

def _read_tf(tf, frame: str) -> Tuple[List[float], List[float]]:
    """
    读取 TF 变换 → (位置列表[x,y,z], 四元数[x,y,z,w])
    对齐: g2_fetch_bottle.py _read_tf()
    """
    t    = tf.get_tf_from_base_link(frame)
    pos  = [t.translation.x, t.translation.y, t.translation.z]
    quat = [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]
    return pos, quat


# ════════════════════════════════════════════════════════════
#  EndEffectorControlGroup 兼容（来自 g2_fetch_bottle.py）
# ════════════════════════════════════════════════════════════

def _get_ee_groups():
    grp = getattr(agibot_gdk, "EndEffectorControlGroup", None)
    if grp is None:
        return 4, 8, 12  # 兜底数值
    return (
        getattr(grp, "kLeftArm",  4),
        getattr(grp, "kRightArm", 8),
        getattr(grp, "kBothArms", 12),
    )


# ════════════════════════════════════════════════════════════
#  手臂控制器
# ════════════════════════════════════════════════════════════

class ArmController:
    """
    手臂 + omnipicker 夹爪控制器。
    支持两种控制路径：
      1. servo_move()       → EndEffectorPose（位姿空间，50Hz 插值）
      2. joint_control()    → JointControlReq（关节空间，π0 推理输出）
    """

    def __init__(self, robot, tf=None):
        """
        robot: agibot_gdk.Robot 对象
        tf:    agibot_gdk.TF 对象（servo_move 需要，joint_control 不需要）
        """
        self.robot = robot
        self.tf    = tf
        self._grp_left, self._grp_right, self._grp_both = _get_ee_groups()

    # ── 模式检查 ─────────────────────────────────────────

    def ensure_servo_mode(self) -> bool:
        """
        确认处于伺服模式（mode=1 或 mode=5）。
        end_effector_pose_control 必须在此模式下使用。
        对齐: g2_fetch_bottle.py ArmController.ensure_servo_mode()
        """
        try:
            status = self.robot.get_motion_control_status()
            mode   = int(status.mode)
            if mode not in (1, 5):
                print(f"[Arm] ⚠️  当前 mode={mode}，需要切换到伺服模式(1 或 5)")
                print("         请在示教器切换后按 Enter 继续...")
                input()
                # 再次检查
                status = self.robot.get_motion_control_status()
                mode   = int(status.mode)
                if mode not in (1, 5):
                    print(f"[Arm] ❌ 仍然不是伺服模式，当前 mode={mode}")
                    return False
            print(f"[Arm] ✅ 伺服模式 mode={mode}")
            return True
        except Exception as e:
            print(f"[Arm] ❌ 获取运动状态失败: {e}")
            return False

    # ── 位姿读取 ─────────────────────────────────────────

    def get_pose(self, arm: str = "right") -> Tuple[List[float], List[float]]:
        """
        读取指定手臂末端当前位姿。
        返回 (pos[x,y,z], quat[x,y,z,w])
        对齐: g2_fetch_bottle.py ArmController.get_current_pose()
        """
        frame = LEFT_EE_FRAME if arm == "left" else RIGHT_EE_FRAME
        return _read_tf(self.tf, frame)

    def get_both_poses(self):
        """读取双臂当前位姿"""
        l_pos, l_q = _read_tf(self.tf, LEFT_EE_FRAME)
        r_pos, r_q = _read_tf(self.tf, RIGHT_EE_FRAME)
        return l_pos, l_q, r_pos, r_q

    # ── 夹爪控制 ─────────────────────────────────────────

    def _get_gripper_pos(self) -> Tuple[float, float]:
        """
        读取当前夹爪位置。
        对齐: g2_fetch_bottle.py ArmController._get_gripper_pos()
        """
        left, right = 0.0, 0.0
        try:
            es = self.robot.get_end_state()
            for side, key in [("left",  "left_end_state"),
                               ("right", "right_end_state")]:
                state      = es.get(key, {})
                end_states = state.get("end_states", [])
                if end_states:
                    pos = float(end_states[0].get("position", 0.0))
                    if side == "left":  left  = pos
                    else:               right = pos
        except Exception:
            pass
        return left, right

    def set_gripper(self, left: float = None, right: float = None):
        """
        设置夹爪位置（omnipicker: [0, 1]）。
        对齐: g2_fetch_bottle.py ArmController.set_gripper()
        """
        cur_l, cur_r = self._get_gripper_pos()
        tgt_l = float(left)  if left  is not None else cur_l
        tgt_r = float(right) if right is not None else cur_r
        action = {
            "left_ee_state":  {"joint_position": tgt_l},
            "right_ee_state": {"joint_position": tgt_r},
        }
        self.robot.move_ee_pos(action)
        print(f"[Gripper] 左={tgt_l:.2f}  右={tgt_r:.2f}")

    def open_gripper(self, arm: str = "right"):
        if arm == "left":
            self.set_gripper(left=GRIPPER_OPEN)
        else:
            self.set_gripper(right=GRIPPER_OPEN)
        time.sleep(0.3)

    def close_gripper(self, arm: str = "right"):
        if arm == "left":
            self.set_gripper(left=GRIPPER_CLOSE)
        else:
            self.set_gripper(right=GRIPPER_CLOSE)
        time.sleep(0.4)

    # ── 伺服移动（位姿空间，数据采集 / 规则层使用）──────

    def servo_move(
        self,
        target_pos:  List[float],
        target_quat: List[float],
        arm:         str   = "right",
        duration_s:  float = 1.5,
    ):
        """
        50Hz 插值伺服移动到目标位姿（EndEffectorPose）。
        必须先调用 ensure_servo_mode()。
        对齐: g2_fetch_bottle.py ArmController.servo_move()
        """
        assert self.tf is not None, "servo_move 需要 TF 对象"
        period = 1.0 / SERVO_HZ
        steps  = max(1, int(duration_s * SERVO_HZ))

        l_pos, l_q, r_pos, r_q = self.get_both_poses()
        if arm == "left":
            start_pos, start_q = l_pos, l_q
            group = self._grp_left
        else:
            start_pos, start_q = r_pos, r_q
            group = self._grp_right

        next_t = time.monotonic()
        for i in range(steps):
            t       = (i + 1) / steps
            cur_pos = _lerp3(start_pos, target_pos, t)
            cur_q   = _quat_slerp(start_q, target_quat, t)

            ep = agibot_gdk.EndEffectorPose()
            ep.life_time = float(SERVO_LIFETIME)
            ep.group     = int(group)

            if arm == "left":
                ep.left_end_effector_pose.position.x    = cur_pos[0]
                ep.left_end_effector_pose.position.y    = cur_pos[1]
                ep.left_end_effector_pose.position.z    = cur_pos[2]
                ep.left_end_effector_pose.orientation.x = cur_q[0]
                ep.left_end_effector_pose.orientation.y = cur_q[1]
                ep.left_end_effector_pose.orientation.z = cur_q[2]
                ep.left_end_effector_pose.orientation.w = cur_q[3]
                ep.right_end_effector_pose.position.x   = r_pos[0]
                ep.right_end_effector_pose.position.y   = r_pos[1]
                ep.right_end_effector_pose.position.z   = r_pos[2]
                ep.right_end_effector_pose.orientation.x = r_q[0]
                ep.right_end_effector_pose.orientation.y = r_q[1]
                ep.right_end_effector_pose.orientation.z = r_q[2]
                ep.right_end_effector_pose.orientation.w = r_q[3]
            else:
                ep.left_end_effector_pose.position.x    = l_pos[0]
                ep.left_end_effector_pose.position.y    = l_pos[1]
                ep.left_end_effector_pose.position.z    = l_pos[2]
                ep.left_end_effector_pose.orientation.x = l_q[0]
                ep.left_end_effector_pose.orientation.y = l_q[1]
                ep.left_end_effector_pose.orientation.z = l_q[2]
                ep.left_end_effector_pose.orientation.w = l_q[3]
                ep.right_end_effector_pose.position.x   = cur_pos[0]
                ep.right_end_effector_pose.position.y   = cur_pos[1]
                ep.right_end_effector_pose.position.z   = cur_pos[2]
                ep.right_end_effector_pose.orientation.x = cur_q[0]
                ep.right_end_effector_pose.orientation.y = cur_q[1]
                ep.right_end_effector_pose.orientation.z = cur_q[2]
                ep.right_end_effector_pose.orientation.w = cur_q[3]

            self.robot.end_effector_pose_control(ep)
            next_t = _sleep_to_rate(next_t, period)

        # 到位保持 0.3s
        for _ in range(max(1, int(0.3 * SERVO_HZ))):
            self.robot.end_effector_pose_control(ep)
            next_t = _sleep_to_rate(next_t, period)

        final, _ = self.get_pose(arm)
        print(f"[Arm] {arm} 末端到达 ({final[0]:.3f},{final[1]:.3f},{final[2]:.3f})")

    # ── 关节控制（π0 推理输出直接调用）──────────────────

    def joint_control(self, joint_positions: np.ndarray, velocity: float = JOINT_VEL):
        """
        发送 14 维关节角指令（π0 输出直接调用）。
        自动 clamp 到限位，不会伤害机器人。
        对齐: mc_example.py publish_control_request()
        """
        positions = joint_positions[:14].tolist()
        safe_pos  = clamp_joints(ALL_ARM_JOINTS, positions)

        req = agibot_gdk.JointControlReq()
        req.life_time        = JOINT_LIFETIME
        req.joint_names      = ALL_ARM_JOINTS
        req.joint_positions  = safe_pos
        req.joint_velocities = [velocity]   # 单值广播到所有关节

        result = self.robot.joint_control_request(req)
        if result != agibot_gdk.GDKRes.kSuccess:
            print(f"[Arm] ⚠️  joint_control_request 返回: {result}")

    # ── 复合动作（数据采集和规则层使用）──────────────────

    def pick_object(self, obj_pos: List[float], arm: str = "right"):
        """
        完整抓取序列：张爪 → 上方 → 下探 → 闭爪 → 抬起
        用于规则层（不经过 π0 推理）或采集演示验证。
        """
        from sort_config import (APPROACH_HEIGHT_ABOVE, GRASP_DOWN_OFFSET,
                                  LIFT_HEIGHT)
        bx, by, bz = obj_pos
        _, cur_q   = self.get_pose(arm)

        self.open_gripper(arm)

        print(f"[Arm] → 上方 ({bx:.2f},{by:.2f},{bz+APPROACH_HEIGHT_ABOVE:.2f})")
        self.servo_move([bx, by, bz + APPROACH_HEIGHT_ABOVE], cur_q, arm)

        print(f"[Arm] → 下探 ({bx:.2f},{by:.2f},{bz+GRASP_DOWN_OFFSET:.2f})")
        self.servo_move([bx, by, bz + GRASP_DOWN_OFFSET], cur_q, arm, duration_s=1.2)

        self.close_gripper(arm)

        print(f"[Arm] → 抬起 ({bx:.2f},{by:.2f},{bz+LIFT_HEIGHT:.2f})")
        self.servo_move([bx, by, bz + LIFT_HEIGHT], cur_q, arm)

    def place_object(self, bin_pos: List[float], bin_quat: List[float],
                     arm: str = "right"):
        """
        完整放置序列：移到容器上方 → 下放 → 张爪 → 抬回
        """
        from sort_config import PLACE_HEIGHT_ABOVE
        px, py, pz = bin_pos

        print(f"[Arm] → 容器上方 ({px:.2f},{py:.2f},{pz+PLACE_HEIGHT_ABOVE:.2f})")
        self.servo_move([px, py, pz + PLACE_HEIGHT_ABOVE], bin_quat, arm)

        print(f"[Arm] → 放置 ({px:.2f},{py:.2f},{pz:.2f})")
        self.servo_move([px, py, pz], bin_quat, arm, duration_s=1.0)

        self.open_gripper(arm)

        print(f"[Arm] → 撤回")
        self.servo_move([px, py, pz + PLACE_HEIGHT_ABOVE + 0.05],
                        bin_quat, arm, duration_s=1.0)

    # ── 状态查询 ─────────────────────────────────────────

    def get_qpos(self) -> np.ndarray:
        """读取双臂关节位置（motor_position），返回 (14,) float32"""
        js = self.robot.get_joint_states()
        sm = {s['name']: s.get('motor_position', 0.0) for s in js['states']}
        return np.array([sm.get(n, 0.0) for n in ALL_ARM_JOINTS], dtype=np.float32)

    def check_errors(self) -> bool:
        """检查是否有错误，True=正常，False=有错误"""
        try:
            st = self.robot.get_whole_body_status()
            errors = {
                '左臂': st.get('left_arm_error',  0),
                '右臂': st.get('right_arm_error',  0),
                '左末端': st.get('left_end_error', 0),
                '右末端': st.get('right_end_error', 0),
            }
            ok = True
            for name, code in errors.items():
                if code != 0:
                    print(f"[Arm] ❌ {name} 错误码: {code}")
                    ok = False
            return ok
        except Exception as e:
            print(f"[Arm] ⚠️  状态检查失败: {e}")
            return True   # 无法确认时放行
