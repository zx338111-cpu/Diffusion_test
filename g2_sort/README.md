# G2 物品分类整理 × π0 完整部署指南

## 文件总览

| 文件 | 作用 |
|------|------|
| `sort_config.py`  | 全局常量：关节名、限位、颜色范围、容器坐标 |
| `sort_vision.py`  | 视觉检测：颜色识别 + 深度 3D 坐标（对齐 g2_fetch_bottle.py） |
| `sort_arm.py`     | 手臂控制：servo_move / joint_control / 夹爪（omnipicker） |
| `sort_collect.py` | 遥操数据采集（50Hz，存 numpy） |
| `sort_convert.py` | 格式转换（numpy → π0 可读 npz + 归一化统计） |
| `sort_run.py`     | 主入口（`--mode rule` 规则验证 / `--mode pi0` 端到端推理） |

---

## 快速开始：5步走

### 第0步：网络 + GDK（必须先做）

```bash
# 开发机 IP 设为 10.42.1.102，网线连 G2（10.42.1.101）
sudo ip addr add 10.42.1.102/24 dev eth0
ping 10.42.1.101

# 安装 GDK
curl -sSL http://10.42.1.101:8849/install.sh | bash

# 每次新终端都要执行这行
source ~/.cache/agibot/app/env.sh

# 安装 Python 依赖
pip install opencv-python numpy
```

---

### 第1步：规则层验证（当天就能跑，无需模型）

```bash
source ~/.cache/agibot/app/env.sh

# --mode rule 不需要 π0 推理服务器
# 先修改 sort_config.py 中的 BIN_POSITIONS 为实际容器坐标！
python3 sort_run.py --mode rule --rounds 3
```

**此步验证：**
- GDK 接口是否正常
- 视觉检测是否识别到物品（颜色/深度）
- 手臂 servo_move 是否能正确抓放
- 容器坐标是否准确

**常见问题：**
- `ensure_servo_mode` 失败 → 在 G2 上位机/示教器切换到伺服模式（mode=5）
- 颜色检测不到 → 修改 `sort_config.py` 的 `COLOR_RANGES` HSV 值
  - 用相机拍一张图，用 `python3 -c "import cv2,numpy as np; img=cv2.imread('test.jpg'); hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); print(hsv[240,320])"` 查物品 HSV 值
- 抓取位置偏 → 先在 `sort_config.py` 中核对 `BIN_POSITIONS`，再用 `_read_tf` 确认 TF

---

### 第2步：采集演示数据

```bash
source ~/.cache/agibot/app/env.sh

# 采集红色物品 → 左侧容器
python3 sort_collect.py --color red --save_dir ./data/sort

# 采集蓝色物品 → 右侧容器
python3 sort_collect.py --color blue --save_dir ./data/sort

# 每种颜色建议采集 30-50 条 episode（每条约 5-8 秒）
```

**采集要求：**
- 每条 episode = 从初始位姿 → 抓取一个物品 → 放入容器 → 撤回
- 物品摆放位置要有变化（训练泛化性）
- 建议每种颜色至少 30 条

**数据量参考（分类整理场景）：**

| 物品数 | 每种颜色 episode 数 | 总时长 | 预期成功率 |
|--------|-------------------|--------|-----------|
| 2 色   | 30-50 条          | ~1 小时 | 65-75%    |
| 3 色   | 50-80 条          | ~2 小时 | 60-70%    |
| 4 色   | 80-120 条         | ~3 小时 | 55-65%    |

---

### 第3步：格式转换

```bash
python3 sort_convert.py \
    --input_dir  ./data/sort \
    --output_dir ./data/sort_lerobot
```

---

### 第4步：Fine-tuning（GPU 机器上）

```bash
# 在 openpi 根目录执行
cd openpi-main

# 将 sort_config.py 中的 action_dim=15 写入训练配置
# 使用已有的 g2_grasp_config.py 为模板，修改 action_dim 和数据路径：

cat > src/openpi/training/misc/g2_sort_config.py << 'EOF'
from openpi.training import config as _config
from openpi.models   import pi0_config as _pi0_config

def get_config():
    return _config.TrainConfig(
        model=_pi0_config.Pi0Config(
            action_dim     = 15,   # 14 臂关节 + 1 夹爪
            action_horizon = 50,
        ),
        train_data_dir = "./data/sort_lerobot",
        pretrained_path = "physical-intelligence/pi0",
        learning_rate   = 1e-4,
        num_train_steps = 50_000,
        batch_size      = 16,
        save_interval   = 5_000,
        output_dir      = "./checkpoints/g2_sort/",
        use_lora        = True,
        lora_rank       = 16,
    )
EOF

python scripts/train.py --config src/openpi/training/misc/g2_sort_config.py
```

---

### 第5步：π0 端到端推理

```bash
# 终端1（GPU 机器）：启动推理服务
cd openpi-main
python scripts/serve_policy.py \
    --policy_name pi0_g2 \
    --checkpoint_path ./checkpoints/g2_sort/step_050000/ \
    --host 0.0.0.0 --port 8000

# 终端2（G2 开发机）：启动分类机器人
source ~/.cache/agibot/app/env.sh
python3 sort_run.py \
    --mode pi0 \
    --server <GPU机器IP>:8000 \
    --rounds 10
```

---

## 调试技巧

### 实时查看相机（用浏览器）

```bash
source ~/.cache/agibot/app/env.sh
python3 camera_web_viewer.py   # 浏览器访问 http://10.42.1.102:5000
```

### 实时打印关节状态

```bash
python3 -c "
import agibot_gdk, time
agibot_gdk.gdk_init()
r = agibot_gdk.Robot()
time.sleep(2)
while True:
    js = r.get_joint_states()
    sm = {s['name']:round(s['motor_position'],3) for s in js['states']}
    la = [sm.get(f'idx2{i}_arm_l_joint{i}',0) for i in range(1,8)]
    ra = [sm.get(f'idx6{i}_arm_r_joint{i}',0) for i in range(1,8)]
    print(f'\r左臂={la}  右臂={ra}', end='', flush=True)
    time.sleep(0.1)
"
```

### 单独测试颜色检测

```bash
python3 -c "
import agibot_gdk, time, cv2, numpy as np
from sort_vision import ObjectDetector, decode_bgr
agibot_gdk.gdk_init()
camera = agibot_gdk.Camera()
time.sleep(2)
det = ObjectDetector(camera, tf=None)
objs = det.detect_all()
for o in objs:
    print(o)
camera.close_camera()
agibot_gdk.gdk_release()
"
```

### 测试 TF 坐标变换（确认容器坐标正确）

```bash
python3 -c "
import agibot_gdk, time
agibot_gdk.gdk_init()
tf = agibot_gdk.TF()
time.sleep(1)
for frame in ['arm_l_end_link', 'arm_r_end_link', 'head_color_optical_frame']:
    try:
        t = tf.get_tf_from_base_link(frame)
        print(f'{frame}: ({t.translation.x:.3f},{t.translation.y:.3f},{t.translation.z:.3f})')
    except Exception as e:
        print(f'{frame}: 失败 - {e}')
agibot_gdk.gdk_release()
"
```

---

## 关键 API 速查

```python
# 关节状态（必须用 motor_position）
js = robot.get_joint_states()
qpos = {s['name']: s['motor_position'] for s in js['states']}

# 关节控制
req = agibot_gdk.JointControlReq()
req.joint_names      = ["idx21_arm_l_joint1", ...]
req.joint_positions  = [0.5, ...]
req.joint_velocities = [0.3]    # 单值广播
req.life_time        = 0.06     # 3个控制周期
robot.joint_control_request(req)

# omnipicker 夹爪 [0=张开, 1=闭合]
robot.move_ee_pos({
    "left_ee_state":  {"joint_position": 0.0},
    "right_ee_state": {"joint_position": 0.7},
})

# 头部朝向
robot.move_head_joint([0.0, 0.3, 0.0], [0.2, 0.2, 0.2])  # 低头看桌面

# 相机（注意：timeout 单位是毫秒）
img = camera.get_latest_image(agibot_gdk.CameraType.kHeadColor, 1000.0)

# 末端位姿伺服（必须在 mode=1/5 下）
ep = agibot_gdk.EndEffectorPose()
ep.life_time = 0.02
ep.group     = agibot_gdk.EndEffectorControlGroup.kRightArm
ep.right_end_effector_pose.position.x = 0.4
...
robot.end_effector_pose_control(ep)
```
