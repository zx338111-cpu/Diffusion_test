#!/usr/bin/env python3
"""
sort_config.py — 物品分类整理场景：全局配置与常量

场景描述：
  桌面上摆放多个物品（如积木、水果、瓶子），机器人识别每个物品的类别，
  依次抓取并放入对应颜色的容器（左侧红色容器 / 右侧蓝色容器）。

物品 → 容器映射（可在此处修改）：
  红色物品  → 左侧红色容器
  蓝色物品  → 右侧蓝色容器
  绿色物品  → 左侧红色容器（可按需修改）
  未知物品  → 右侧蓝色容器（兜底）
"""

import math

# ════════════════════════════════════════════════════════════
#  关节名称（来自 mc_example.py，22 个关节完整列表）
# ════════════════════════════════════════════════════════════
WAIST_JOINTS = [
    "idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3",
    "idx04_body_joint4", "idx05_body_joint5",
]
HEAD_JOINTS = [
    "idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3",
]
ARM_L_JOINTS = [
    "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
    "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
]
ARM_R_JOINTS = [
    "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3",
    "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
]
ALL_ARM_JOINTS = ARM_L_JOINTS + ARM_R_JOINTS   # 14维，π0 state/action 维度

# ════════════════════════════════════════════════════════════
#  关节限位（来自 g2_motion_control.py）
#  单位：弧度。超出范围会被 clamp，不会伤害机器人。
# ════════════════════════════════════════════════════════════
JOINT_LIMITS = {
    "idx01_body_joint1": (-1.082104,  0.000174),
    "idx02_body_joint2": (-0.000174,  2.652900),
    "idx03_body_joint3": (-1.919862,  1.570970),
    "idx04_body_joint4": (-0.436332,  0.436332),
    "idx05_body_joint5": (-3.045599,  3.045599),
    "idx11_head_joint1": (-1.570970,  1.570970),
    "idx12_head_joint2": (-0.349240,  0.349240),
    "idx13_head_joint3": (-0.534773,  0.534773),
    "idx21_arm_l_joint1": (-3.071796,  3.071796),
    "idx22_arm_l_joint2": (-2.059505,  2.059505),
    "idx23_arm_l_joint3": (-3.071796,  3.071796),
    "idx24_arm_l_joint4": (-2.495838,  1.012308),
    "idx25_arm_l_joint5": (-3.071796,  3.071796),
    "idx26_arm_l_joint6": (-1.012308,  1.012308),
    "idx27_arm_l_joint7": (-1.535907,  1.535907),
    "idx61_arm_r_joint1": (-3.071796,  3.071796),
    "idx62_arm_r_joint2": (-2.059505,  2.059505),
    "idx63_arm_r_joint3": (-3.071796,  3.071796),
    "idx64_arm_r_joint4": (-2.495838,  1.012308),
    "idx65_arm_r_joint5": (-3.071796,  3.071796),
    "idx66_arm_r_joint6": (-1.012308,  1.012308),
    "idx67_arm_r_joint7": (-1.535907,  1.535907),
}

def clamp_joints(names, positions):
    """将关节目标位置 clip 到安全限位内"""
    out = []
    for n, p in zip(names, positions):
        if n in JOINT_LIMITS:
            lo, hi = JOINT_LIMITS[n]
            p = max(lo, min(hi, p))
        out.append(p)
    return out


# ════════════════════════════════════════════════════════════
#  控制参数
# ════════════════════════════════════════════════════════════
CONTROL_HZ      = 50          # 关节控制频率
FRAME_PERIOD    = 1.0 / CONTROL_HZ
SERVO_HZ        = 50          # 末端伺服频率（与关节控制一致）
JOINT_VEL       = 0.3         # 默认关节速度 rad/s
JOINT_LIFETIME  = 0.06        # JointControlReq.life_time（3个控制周期）
SERVO_LIFETIME  = 0.02        # EndEffectorPose.life_time（1个控制周期）

# omnipicker 夹爪位置范围 [0,1]：0=张开, 1=闭合（来自 GDK 文档）
GRIPPER_OPEN    = 0.0
GRIPPER_CLOSE   = 0.7         # 根据物品大小调整（0.5~0.9）

# 末端执行器 frame 名称（来自 g2_fetch_bottle.py）
LEFT_EE_FRAME   = "arm_l_end_link"
RIGHT_EE_FRAME  = "arm_r_end_link"


# ════════════════════════════════════════════════════════════
#  物品颜色 → HSV 检测范围
#  (H: 0-179, S: 0-255, V: 0-255) OpenCV HSV 空间
# ════════════════════════════════════════════════════════════
COLOR_RANGES = {
    "red": [
        # 红色跨越 H=0 和 H=179，需要两段
        {"lower": [0, 80, 80],   "upper": [10, 255, 255]},
        {"lower": [165, 80, 80], "upper": [179, 255, 255]},
    ],
    "blue": [
        {"lower": [95, 80, 80],  "upper": [130, 255, 255]},
    ],
    "green": [
        {"lower": [40, 60, 60],  "upper": [80, 255, 255]},
    ],
    "yellow": [
        {"lower": [20, 80, 80],  "upper": [40, 255, 255]},
    ],
}

# 最小轮廓面积（过滤噪声）
MIN_CONTOUR_AREA = 800   # 像素²

# 物品 → 容器 映射（"left" 或 "right"）
ITEM_TO_BIN = {
    "red":    "left",    # 红色物品 → 左侧容器
    "blue":   "right",   # 蓝色物品 → 右侧容器
    "green":  "left",    # 绿色物品 → 左侧容器（可改）
    "yellow": "right",   # 黄色物品 → 右侧容器（可改）
    "unknown":"right",   # 未知物品 → 右侧兜底
}

# 每次抓取使用哪只手臂
GRASP_ARM = "right"   # 默认右臂抓取（可改为 "left"）


# ════════════════════════════════════════════════════════════
#  容器位置（base_link 坐标系，单位：米）
#  需要根据实际摆放位置修改！
#  用 step1_verify_gdk.py 中的 TF 工具测量。
# ════════════════════════════════════════════════════════════
BIN_POSITIONS = {
    "left":  {"pos": [0.45, 0.25, 0.15], "quat": [0.0, 0.0, 0.0, 1.0]},
    "right": {"pos": [0.45, -0.25, 0.15], "quat": [0.0, 0.0, 0.0, 1.0]},
}

# 抓取参数
APPROACH_HEIGHT_ABOVE = 0.12  # 物品上方 12cm 处接近
GRASP_DOWN_OFFSET     = 0.01  # 下探 1cm 抓取
LIFT_HEIGHT           = 0.18  # 抓起后抬升 18cm
PLACE_HEIGHT_ABOVE    = 0.08  # 容器上方 8cm 放置


# ════════════════════════════════════════════════════════════
#  头部朝向（用于"低头看桌面"）
#  来自 g2_fetch_bottle.py TaskConfig
# ════════════════════════════════════════════════════════════
HEAD_LOOK_DOWN    = [0.0, 0.3, 0.0]   # [joint1, joint2, joint3]
HEAD_LOOK_FORWARD = [0.0, 0.0, 0.0]
HEAD_VEL          = [0.2, 0.2, 0.2]


# ════════════════════════════════════════════════════════════
#  π0 模型参数（Fine-tuning 和推理共用）
# ════════════════════════════════════════════════════════════
PI0_ACTION_DIM     = 15   # 14 臂关节 + 1 夹爪
PI0_ACTION_HORIZON = 50   # 1 秒 @50Hz
PI0_IMAGE_SIZE     = 224  # π0 标准输入尺寸

# 语言指令模板（π0 prompt）
# 采集时和推理时用同一套模板，确保分布一致
LANG_TEMPLATES = {
    "red":    "把红色物品放入左侧红色容器",
    "blue":   "把蓝色物品放入右侧蓝色容器",
    "green":  "把绿色物品放入左侧容器",
    "yellow": "把黄色物品放入右侧容器",
    "unknown":"把物品放入右侧容器",
    "any":    "识别桌面物品并放入对应颜色的容器",   # 通用指令
}
