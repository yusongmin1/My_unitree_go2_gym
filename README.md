# Go2 四足、后腿和前腿切换

新增的 [Go2 SET 跳远、后空翻和侧空翻任务](docs/AGILE.md) 有独立的训练、交互和评测入口。

mjlab 任务名为 `Mjlab-Stand-Switch-Unitree-Go2`。在同一回合中，一套 PPO 策略控制 12 个关节，可从四足站立切换为后腿或前腿支撑，再切回四足。直接在两种双足模式间切换时，参考姿态会经过四足。有速度指令时各模式都持续踏步；四足零速时静止站立，双足零速时原地踏步。任务在平地仿真中运行，尚未做实机验证。

## 目录结构

```text
go2_stand/
├── go2_stand/          任务包：环境、奖励、指令、参考轨迹、HIM 和 SET 模块，以及机器人 XML 和参考动作数据
├── scripts/            训练、回放、评估、导出和 Sim2Sim 入口，均在项目根目录运行
├── tests/              CPU 单元测试，不编译 Warp 内核
├── docs/               专题文档：HIM.md、AGILE.md
├── logs/               训练日志、检查点和评估结果（不入库）
└── pyproject.toml
```

| 入口 | 作用 |
|---|---|
| `scripts/train.sh` | 训练站立切换任务，`--him` 训练 HIM 版本 |
| `scripts/train_agile.sh` | 训练 SET 特技任务（RJ、RB、RS） |
| `scripts/status.sh` | 查看 `logs/train.log` 中后台训练的进度 |
| `scripts/play.py` | Viser 回放并导出 ONNX |
| `scripts/export.py` | 导出 TorchScript 和 ONNX，由 `play.py` 调用 |
| `scripts/evaluate.py` | 仿真评估模式切换 |
| `scripts/eval_velocity_grid.py` | 速度跟踪 RMSE 热力图 |
| `scripts/sim2sim.sh`、`scripts/sim2sim.py` | 原生 MuJoCo Sim2Sim，手柄或键盘控制 |
| `scripts/agile.py`、`scripts/calibrate_agile.py` | SET 特技的两阶段训练、评测和 PD 修正校准，见 [AGILE.md](docs/AGILE.md) |

所有脚本都从项目根目录取相对路径，可在任意目录调用，`.sh` 会自动切换到根目录。

## 安装

```bash
cd go2_stand
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e .
```

一次安装即包含训练、play、评估和 Sim2Sim（pygame、pynput）的全部依赖。要求 Linux、Python ≥ 3.11，训练需要 NVIDIA GPU 和 CUDA 版 PyTorch。

## 训练

```bash
scripts/train.sh            # 从头训练
scripts/train.sh --resume   # 续训，自动加载本任务最新的模型
scripts/train.sh --him      # HIM（HIMLoco 混合内部模型）版本，可加 --resume
```

模型保存在 `logs/rsl_rl/go2_stand_proprio/<时间>/model_*.pt`，HIM 版本保存在 `logs/rsl_rl/go2_stand_him/`。

HIM 版本（`go2_stand/him.py`）：估计器输入 5 帧历史加当前帧（6 × 51），输出 3 维速度估计（水平航向系 vx、vy 和竖直速度）和 16 维单位潜变量；策略输入为当前帧加速度估计和潜变量（70 维）。估计器用独立的 Adam（学习率 1e-3）训练，损失为速度回归加 32 个原型的交换对比损失，PPO 梯度不经过估计器。Critic 与原任务相同。网络、电机惯量、随机化、Sim2Sim 和结果见 [HIM.md](docs/HIM.md)。

## Play

```bash
.venv/bin/python scripts/play.py
.venv/bin/python scripts/play.py --him   # HIM 版本，ONNX 输入为 6 帧历史展平后的 306 维（旧帧在前）
```

自动加载最新模型，并把 ONNX 导出到该模型目录下的 `export/policy.onnx`。用 `--checkpoint 路径` 指定模型，用 `--onnx-output 路径` 指定 ONNX 输出位置。在 Viser 的 Commands → Go2 command 中选择支撑模式并拖动速度滑块，选 Auto 恢复自动采样。

部署端用 ONNX Runtime 加载 `policy.onnx`：输入为 51 维 Actor 观测（`stand_switch_cmd / ang_vel / gravity_vec / dof_pos / dof_vel / actions`），输出为 12 维残差动作。参考轨迹、步态相位、动作缩放和 PD 由部署端计算（`residual_reference: true`）。

## 评估与监控

```bash
.venv/bin/python scripts/evaluate.py
.venv/bin/python -m tensorboard.main --logdir logs/rsl_rl/go2_stand_proprio
```

## 测试

CPU 单元测试，不需要 GPU，在项目根目录逐个运行：

```bash
for t in tests/test_*.py; do .venv/bin/python "$t"; done
```

## 指令与策略

Actor 输入 51 维，其中前 9 维为 `cmd`。下表从 0 开始编号。四条腿顺序为 FL、FR、RL、RR，各腿的关节顺序为 hip、thigh、calf。

| 索引 | 含义 |
|---|---|
| 0–2 | 目标 vx、vy（m/s）和目标偏航角速度（rad/s） |
| 3–5 | 模式独热编码，依次对应四足、后腿支撑、前腿支撑 |
| 6 | 连续过渡量，四足为 0，后腿为 +1，前腿为 −1 |
| 7–8 | 行走时为 1.8 Hz 步态相位的正弦和余弦，四足静止时为 (0, 0) |
| 9–11 | 机身坐标系下的 IMU 三轴陀螺仪原始读数 |
| 12–14 | 机身坐标系下的重力方向 |
| 15–26 | 12 个关节相对初始姿态的角度 |
| 27–38 | 12 个关节速度乘以 0.05 |
| 39–50 | 上一步的 12 维动作 |

Critic 共 62 维，在这 51 维之后追加 3 维实际平面速度与世界竖直轴角速度、4 维足端接触状态、4 维足底离地高度。训练奖励、仿真评估和界面可以读取这些真实量。Actor 和 Sim2Sim 策略输入均不读取这些量。实机需提供与仿真同坐标系的 IMU 读数和重力方向估计。

### AMP_mjlab Go2 资产和训练随机化

参考本地 `AMP_mjlab` 的 `Unitree-Go2-AMP-Flat` 配置（仓库 HEAD 为 `83ed8c9`）。将 `src/assets/robots/unitree_go2/xmls/` 中的机器人、场景 XML 和网格完整复制到 `go2_stand/xmls/`。机身名称改为 `trunk`，接触检测和原生 MuJoCo Sim2Sim 同步更新。训练仍使用站立任务的平地、速度指令和 51 维 Actor。

**执行器和接触**

`go2_stand/robot.py` 按参考任务的 `go2_constants.py` 配置位置执行器。电机转子惯量为 0.000111842 kg·m²，编译时用转子惯量乘减速比平方覆盖 XML 的默认 armature。令 ω = 2π × 10 rad/s，Kp = armature × ω²，Kd = 4 × armature × ω。

| 关节 | 减速比 | 折算惯量（kg·m²） | 力矩上限（N·m） |
|---|---:|---:|---:|
| hip、thigh | 6.33 | 0.004481386 | 23.7 |
| calf | 12.1536 | 0.016520181 | 35.5 |

软关节限位系数为 0.9，关闭自碰撞。足端标称摩擦系数 0.6，condim 为 3，solimp 为 (0.9, 0.95, 0.023)。场景求解器沿用站立任务的 elliptic 和 impratio 5。初始机身高度调整为 0.3141 m，前后双足起身轨迹已针对新动力学重新优化。

**训练随机化与动作延迟**

| 时机 | 参数和分布 |
|---|---|
| 环境初始化 | 机身质量加均匀偏移 ±1 kg，12 个 hip、thigh、calf 连杆质量分别乘均匀倍率 0.9–1.1。沿用 AMP 的 `dr.body_mass`，只改变质量，惯性张量保持不变 |
| 环境初始化 | 每个关节的 Kp、Kd 各自独立乘 0.9–1.1 的对数均匀倍率 |
| 环境初始化 | 每个电机独立采样均匀扭矩倍率 s ∈ [0.9, 1.1]，作用于限幅后的输出 |
| 环境初始化 | 每台机器人四足共享摩擦系数，均匀采样 0.3–1.2。各关节编码器偏置 ±0.01 rad，作用于位置控制目标 |
| 环境初始化 | 机身质心沿 x、y、z 各偏移 ±0.025 m |
| 每次复位 | 在四足站姿上给各关节添加 ±0.1 rad 均匀扰动，初始关节速度为零。保留四足起步，不采样 AMP 动作片段 |
| 每隔 4–6 s | 线速度推扰 x、y、z 分别为 ±0.5、±0.5、±0.2 m/s，角速度推扰 roll、pitch、yaw 分别为 ±0.52、±0.52、±0.78 rad/s |
| 每个物理步 | 位置目标延迟均匀抽取 0–3 个物理步，每步 5 ms，即 0–15 ms。策略周期为 20 ms |

站立任务每回合最长 20 s（1000 个控制步），跌倒会提前复位。参考 AMP Go2 训练回合最长 20 s，推扰间隔为 1–3 s。站立任务将间隔延长至 4–6 s，保留原推扰幅度。

站立训练额外开启了参考 Go2 配置关闭的 PD 和质量随机化，并加入人形任务的输出扭矩倍率。hip 和 thigh 的标称 Kp/Kd 为 17.692/1.126，calf 为 65.219/4.152。

扭矩计算为 `τ = s × clip(Kp′ × (q目标 − q) − Kd′ × q速度, −L, L)`，L 为表中标称力矩上限。对内置位置执行器，同步将已随机化的 PD 增益和标称上下限乘同一个 s，等效实现限幅后缩放。未饱和时增益相对标称值的组合范围为 0.81–1.21。没有另加独立的力矩上限随机化。

为便于复现，`play=True` 的回放、评估和 Sim2Sim 均关闭上述随机化、延迟和观测噪声。

**Actor 观测噪声**

训练时各分量独立叠加零中心均匀噪声。IMU 角速度为 ±0.2 rad/s，重力投影为 ±0.05，关节位置为 ±0.01 rad，关节速度为 ±0.5 rad/s（乘 0.05 后为 ±0.025）。全部 9 维 `cmd` 和上一步动作均不加噪声。Critic 使用干净观测。

旧的 51 维检查点仍可加载，但动力学和起身轨迹已变化。建议从头训练，重新评估后再比较表现。

### 髋关节

四条腿的 hip 参考角在全部模式和切换轨迹中均为 0°。大腿和小腿的起身中间点已按新的 hip 参考角重新优化。每个 hip 的残差动作乘以 0.055 rad，动作限幅为 ±3，因此 PD 目标角最大约 ±9.45°。负载和动态响应会让实际关节角偏离目标。奖励按实际关节角的平方惩罚，超过 6° 的部分额外惩罚，保留横向平衡能力。

训练日志中的 `hip_abs_deg` 为四个 hip 实际绝对角的回合平均值，`hip_peak_deg` 记录回合内最大绝对角。评估则按指令选择参与踏步的腿，输出各阶段最后 1.5 秒的平均绝对角与第 95 百分位，单位为度。


## Sim2Sim 与手柄

```bash
scripts/sim2sim.sh
```

Sim2Sim 直接加载 `go2_stand/xmls/scene_go2.xml`，使用 MuJoCo 位置执行器和 CPU PyTorch 推理，pygame 读取手柄、pynput 读取键盘，依赖已随安装一起装好。

启动时从最近训练目录选择轮次最高的检查点。也可用 `--checkpoint` 或 `--load_model` 指定模型，终端会打印加载的检查点。训练与原生仿真共享 `go2_stand/motion.py` 中的参考轨迹、步态时钟和折算惯量。仿真频率 200 Hz，控制频率 50 Hz。启动和跌倒复位均从四足开始，选定的模式会一直保持，直到切换或复位。窗口左上角显示目标模式、过渡量、速度指令、实测速度和误差，机身上方的绿色箭头表示目标速度，蓝色箭头表示实际速度。

| 操作 | 手柄（标准布局） | 键盘 |
|---|---|---|
| 前进 / 后退 | 左摇杆上 / 下 | W / S |
| 左移 / 右移 | 左摇杆左 / 右 | A / D |
| 左转 / 右转 | 右摇杆左 / 右 | Q / E |
| 四足 | 下方 A / × | 0 |
| 后腿支撑 | 上方 Y / △ | 1 |
| 前腿支撑 | 左侧 X / □ | 2 |
| 速度清零（四足静止站立，双足原地踏步） | 右侧 B / ○ | 空格 |
| 复位到初始四足姿态 | Start | R |
| 降低 / 提高前进速度档位 | LB / RB | [ / ] |
| 退出 | 关闭窗口 | Ctrl+C |

表中按键方向指右侧四颗面键的位置。摇杆回中时速度指令立即归零。按下清零键、复位、手柄断开或更换设备之后，先松开方向键并让摇杆回中，再重新推动。默认死区 12%，满量程与训练范围一致：四足前后 ±1.0 m/s、横向 ±0.8 m/s、转向 ±1.0 rad/s；双足前后 ±0.55 m/s、转向 ±0.80 rad/s，横向固定为 0。切换模式时当前速度按新模式的上限截断。速度上升有约 0.2 秒的斜坡。速度档位只缩放前进方向上限，分半速和满速两档，默认满速，切换时终端打印当前上限。鼠标左键拖动转动视角，滚轮缩放。

```bash
# 固定某个训练模型
scripts/sim2sim.sh --checkpoint logs/rsl_rl/go2_stand_proprio/<时间>/model_<轮次>.pt
scripts/sim2sim.sh --him   # HIM 版本，自动维护 6 帧历史
```
## 速度跟踪 RMSE 热力图

在项目根目录运行 `scripts/eval_velocity_grid.py`。默认使用 mjlab 的 GPU 并行仿真和最近的 51 维策略检查点，无需手柄或显示器。结果保存在 `logs/velocity_grid/`。重复运行会覆盖同名文件，比较不同模型时请用 `--out` 分开保存。

```bash
# 训练范围，三种步态共 6 张热力图
.venv/bin/python scripts/eval_velocity_grid.py
.venv/bin/python scripts/eval_velocity_grid.py --him   # HIM 版本，保存到 logs/velocity_grid_him/
```

HIM 版本的更多命令和结果见 [HIM.md](docs/HIM.md#速度跟踪-rmse-热力图)。



### PPO 探索和动作限幅

`Mean action std` 是 12 个动作维度的平均采样标准差，位于动作裁剪和关节缩放之前。它不等于速度误差的方差。初始标准差为 0.45，各维可独立学习，范围为 0.08–0.55。熵系数为 0.001。训练器在加载检查点及每次优化后将 log_std 参数限制在对应范围内。确定性推理仍使用策略均值。

当 hip 残差动作绝对值超过 2 时，`hip_action_limit` 对超出部分的平方取四腿平均，权重为 −0.25。原有的 ±3 硬限幅和 0.055 rad 动作缩放保持不变。`Episode_Metrics/hip_clip_fraction` 表示四个 hip 动作触及硬限幅的平均比例，范围为 0–1。如果它接近 1，即使标准差正常，也要检查策略均值是否已经饱和。旧模型若长期饱和，建议从头训练。仅修正标准差无法恢复已饱和的均值。

### 速度跟踪误差和训练日志

终端按 `Episode_Reward`、`Episode_Termination`、`Episode_Metrics` 分组显示，组内按名称排序。TensorBoard 和 `scripts/status.sh` 均可查看以下两项，越小越好。

| 指标 | 每步误差 | 单位 |
|---|---|---|
| `Episode_Metrics/error_vel_xy` | √((vx − vx_cmd)² + (vy − vy_cmd)²) | m/s |
| `Episode_Metrics/error_vel_yaw` | 实际偏航角速度与指令之差的绝对值 | rad/s |

训练按实际回合步数取平均，包含起身、切换和推扰。线速度使用水平航向坐标系，偏航角速度沿世界竖直轴计算。零速指令也计入统计。评估按各阶段最后 1.5 秒取平均，Sim2Sim 窗口显示瞬时误差。误差只用于记录，不加入 Actor 观测。

`evaluate.py` 默认运行 64 个仿真回合，测试 0→1→2→0 与 0→2→1→0 两个顺序，每个顺序分零速和运动两组，每组 16 次。用 `--velocity 0.2 0.0 0.3` 可改运动组的指令。只统计未发生复位的连续轨迹，各阶段取最后 1.5 秒。survived 为累计未跌倒数，support 为满足姿态与支撑要求的帧占比，gait_match 为相位与脚接触或抬脚状态的符合度。marching 要求支撑达标帧至少 90%，且每条参与踏步的腿都至少两次抬高超过 2 cm 并落地。零速组的四足阶段为静止站立，只要求支撑达标，不要求抬脚。运动组默认指令为 (0.18, 0, 0.2)，双足阶段不再训练横移。xy_rmse、yaw_rmse 分别是幸存回合的平面速度和偏航角速度均方根误差。训练早期可能没有回合通过全部切换。


## TODO

- [x] 随机化信息与obs噪声
- [x] 转子惯量
- [x] 推扰
- [x] 添加him模块
- [x] 方差在不断扩大
- [ ] 添加随机化之后跟踪与步态会降低很多
- [ ] 参考轨迹效果不好
- [ ] 站立起来是站歪的状态
- [ ] 关节不平滑
- [ ] 离地的双脚未进行约束
- [ ] 基座一晃一晃的
- [ ] 实物机器人在下发速度为0的时候，实际速度并不为0
- [ ] 粗糙与斜坡地形