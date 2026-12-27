# Go2 四足、后腿和前腿切换

新增的 [Go2 SET 跳远、后空翻和侧空翻任务](docs/AGILE.md) 有独立的训练、交互和评测入口。

mjlab 任务名为 `Mjlab-Stand-Switch-Unitree-Go2`。在同一回合中，一套 PPO 策略控制 12 个关节，可从四足站立切换为后腿或前腿支撑，再切回四足。策略输出叠加在数据驱动的参考关节角上：四足小跑参考来自 `/home/zju/TO` 的轨迹优化结果，起身、落下和双足站姿来自 AnyMotion（AnyFlip）的 Go2 姿态切换轨迹，见[参考轨迹](#参考轨迹)。直接在两种双足模式间切换时，参考姿态会经过四足。有速度指令时各模式都持续踏步；四足零速时静止站立，双足零速时原地踏步。任务在平地仿真中运行，尚未做实机验证。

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
| `scripts/build_reference.py` | 由 TO 和 AnyFlip 轨迹生成参考表 `go2_stand/motions/stand_reference.npz` |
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

### 无参考动作版本（walk-these-ways 奖励）

`go2_stand/noref.py`。任务名 `Mjlab-Stand-Switch-NoRef-Unitree-Go2` 和 `Mjlab-Stand-Switch-NoRef-HIM-Unitree-Go2`，日志保存到 `logs/rsl_rl/go2_stand_noref/` 和 `go2_stand_noref_him/`。`train.sh`、`play.py`、`evaluate.py` 都加 `--noref`，可与 `--him` 组合使用。

```bash
scripts/train.sh --noref --him --env.scene.num-envs 4096
.venv/bin/python scripts/play.py --noref --him
.venv/bin/python scripts/evaluate.py --noref --him
.venv/bin/python scripts/analyze_gait.py --him --reference-checkpoint <参考版 model_*.pt>
scripts/sim2sim.sh --him --noref   # PD 目标为默认角 + 缩放后的动作，不叠加参考
```

- 动作为 `q* = q_default + s·a`，s 为 hip 0.15、thigh 0.6、calf 0.45 rad，不使用 TO 和 AnyFlip 参考。`stand_still` 和 `hip_neutral` 改为相对默认角计算，`hip_neutral` 权重降为 −5。
- 姿态目标随过渡量 t 线性变化：仰角 `−t·90°`，高度 `0.31 + 0.17·|t|` m。
- `steps` 换成 walk-these-ways 的三项，只作用于参与支撑的腿：摆动相接触力 `swing_force`（−4，σ=100 N²），支撑相足端速度 `stance_velocity`（−4，σ=10），摆动高度跟踪 `swing_height`（−500，三角形曲线峰值 5 cm）。步频仍为 2 Hz，摆动占比 0.445。
- `analyze_gait.py` 在固定指令下输出步频、占空比、抬脚峰高、与时钟的一致性、对角同步、支撑脚打滑、相对目标姿态的倾角、竖直速度、动作变化率和力矩 RMS。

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
| 6 | 连续过渡量 t，四足为 0，后腿为 +1，前腿为 −1。切换时以 1/1.32 s⁻¹ 匀速变化，四足到双足历时 1.32 s |
| 7–8 | 行走时为 2 Hz 步态相位的正弦和余弦（相位 0 为 FL、RR 离地），四足静止时为 (0, 0) |
| 9–11 | 机身坐标系下的 IMU 三轴陀螺仪原始读数 |
| 12–14 | 机身坐标系下的重力方向 |
| 15–26 | 12 个关节相对初始姿态的角度 |
| 27–38 | 12 个关节速度乘以 0.05 |
| 39–50 | 上一步的 12 维动作 |

Critic 共 62 维，在这 51 维之后追加 3 维实际平面速度与世界竖直轴角速度、4 维足端接触状态、4 维足底离地高度。训练奖励、仿真评估和界面可以读取这些真实量。Actor 和 Sim2Sim 策略输入均不读取这些量。实机需提供与仿真同坐标系的 IMU 读数和重力方向估计。

## 参考轨迹

动作为残差形式：PD 目标 `q* = q_ref + s ⊙ a`，`a` 为限幅 ±3 的策略输出，缩放 s 为 hip 0.055、thigh 0.38、calf 0.35 rad。`q_ref` 由 `go2_stand/motion.py` 按指令实时计算，查表数据为 `go2_stand/motions/stand_reference.npz`，由下列命令从原始轨迹重新生成：

```bash
.venv/bin/python scripts/build_reference.py \
  --to /home/zju/TO/trajectories \
  --anyflip /home/zju/Downloads/anymotion-main/outputs/anyflip/motions/go2
```

| 部分 | 数据来源 | 处理方式 |
|---|---|---|
| 四足小跑 | `/home/zju/TO/trajectories/go2_trot_*_v*.txt`，共 24 条：前后、横移、斜向、原地转向和圆弧转弯，速度 0.3–1.0 m/s，50 Hz | 去掉首尾的起步和收步插值，只取稳态周期。以 FL 离地为相位 0，把每个周期重采样到 25 个相位格。用实测的航向系 vx、vy 和偏航角速度 wz，在每个相位格对 12 个关节做最小二乘拟合：`q(φ) = A0(φ) + vx·Ax(φ) + vy·Ay(φ) + wz·Aw(φ)`。拟合 RMS 误差 0.035 rad |
| 站立姿态 | 上述拟合的原地踏步项 A0 在一个周期内的均值 | 四足静止参考为 thigh ≈ 0.73、calf ≈ −1.62，hip 为 0，机身高度 0.327 m |
| 起身 / 落下 | AnyFlip Go2 片段 `Q2H`、`H2Q`（后腿）和 `Q2F`、`F2Q`（前腿），50 Hz | 只取片段中关节在动的 67 帧（1.32 s），按 \|t\| 从 0 到 1 索引。起身用 Q2X，落下用 X2Q 的倒放，两者中段最多相差 0.12 rad |
| 双足站姿 | AnyFlip 片段末帧 | 后腿站立：后腿 thigh 2.448、calf −1.801，前腿收于 0.898 / −1.801，机身仰角 −89.8°、高度 0.482 m。前腿站立：前腿 thigh −0.606、calf −1.8，机身俯角 +90°、高度 0.481 m |

TO 轨迹的周期为 0.5 s，对角腿每次摆动占周期的 44.5%，所以训练步态时钟改为 2 Hz。参考的计算方式如下，t 为指令第 6 维，p = |t|：

1. 姿态切换项：在 AnyFlip 路径上按 p 线性插值，起身路径与落下路径按权重 w 混合。w 在 |t| 增大时以 0.25 s 过渡到 1，在 |t| 减小时过渡到 0。中途反向时两条路径平滑交接，两端两条路径重合。
2. 站姿对齐：AnyFlip 片段以蹲姿（0.9 / −1.8，高 0.288 m）开始，再加上 `(1 − p)·(q_TO站姿 − q_蹲姿)`，使四足端与 TO 站姿一致，双足端保持 AnyFlip 原样。
3. 四足步态：叠加 `(1 − 2p)²₊ · [q_TO(φ, vx, vy, wz) − q_TO站姿]`，p ≥ 0.5 后为 0。零速四足保持站姿，相位冻结。
4. 双足踏步：对支撑腿按 TO 的摆动窗口取 `swing = sin(π·ψ/0.445)`，ψ 为该腿的局部相位。thigh 加 `0.125·lift`，calf 减 `0.25·lift`，`lift = swing·(2p − 1)²₊`，p ≤ 0.5 时为 0。双足没有 TO 数据，这里沿用解析抬腿。

奖励中的机身姿态目标和高度目标也来自同一张表：仰角目标 θ(t) 为 AnyFlip 路径的机身俯仰，高度目标 h(t) 为路径高度加 `(1 − p)·(0.327 − 0.288)`。四足时为 0° / 0.327 m，后腿站立时为 −89.8° / 0.482 m，前腿站立时为 +90° / 0.481 m。

## 奖励

奖励均来自 `go2_stand/config.py` 和 `go2_stand/objectives.py`。mjlab 每步的奖励为 `Σ 权重 × 原始值 × dt`，dt = 0.02 s。下文中：

- `g` 为机身坐标系的重力方向。
- `e = 2 + 2(g_z·cosθ − g_x·sinθ)` 为相对目标仰角 θ(t) 的姿态误差。完全对齐时为 0，俯仰偏差为 δ 时等于 `2 − 2cos δ`。
- `v` 为水平航向系的实际速度 (vx, vy) 和世界竖直轴角速度 wz，`c` 为指令。
- 参与支撑的腿由过渡量决定：前腿在 t < 0.42 时参与，后腿在 t > −0.42 时参与。四足时 4 条腿都参与，后腿站立时只有后腿，前腿站立时只有前腿。

**正向奖励**

| 名称 | 权重 | 原始值 | 作用 |
|---|---:|---|---|
| `attitude` | 5.0 | `0.6·exp(−e/0.16) + 0.4 − 0.45·e` | 机身仰角跟随参考，偏差大时变为负值 |
| `height` | 1.5 | `exp(−((z − h(t))/0.095)²)` | 机身高度跟随参考 |
| `support` | 2.0 | `loaded × floating`。`loaded` 为参与腿中是否至少一条着地；四足时 `floating = 1`，双足时为两条不参与的腿 `clamp(离地高度/0.24, 0, 1)·(1 − 接触)` 的均值 | 支撑腿着地，悬空腿抬离地面 24 cm 以上 |
| `steps` | 3.0 | 对参与的腿：摆动期（swing > 0）取 `(1 − 接触)·exp(−((离地高度 − 0.045·swing)/0.023)²)`，支撑期取接触值。按参与腿求平均，再乘 `exp(−e/0.6)` | 按参考相位抬脚和落脚，最大抬脚高度 4.5 cm |
| `linear` | 2.5 | `exp(−‖v_xy − c_xy‖²/0.32² − e/0.5)` | 平面速度跟踪，姿态不对时打折 |
| `yaw` | 1.5 | `exp(−(wz − c_wz)²/0.45² − e/0.5)` | 偏航角速度跟踪 |
| `free_legs` | 1.0 | 双足保持期（已到达后腿或前腿模式且 \|t\| > 0.99）取 `exp(−Σ(q − q_default)²)`，其他时刻为 0。求和只算悬空的两条腿共 6 个关节：后腿站立时为 FL、FR，前腿倒立时为 RL、RR。`q_default` 为 0 / 0.82 / −1.64 | 悬空腿收在默认关节角附近，不当配重乱摆。核宽取 1 rad²：后腿站立时策略曾把前腿甩开约 1 rad 来配重，偏差平方和达 1.8，若用 0.25 的窄核，奖励饱和到 0.001，梯度消失 |

**惩罚项**

| 名称 | 权重 | 原始值 | 作用 |
|---|---:|---|---|
| `slip` | −0.25 | `Σ 接触·‖足端水平速度‖²` | 着地脚打滑 |
| `wobble` | −0.045 | `ωx² + ωy²`（世界系） | 机身横滚、俯仰晃动 |
| `lin_vel_z` | −2.0 | `gain·vz²`，`gain = [已到达目标模式]·clamp(稳定时间/0.2 s, 0, 1)` | 只在模式保持期惩罚竖直速度，不妨碍起身和落下 |
| `action_rate` | −0.025 | `‖a_t − a_{t−1}‖²` | 动作突变 |
| `torque` | −1.2e−4 | `‖τ‖²` | 力矩 |
| `speed` | −6e−4 | `‖q̇‖²` | 关节速度 |
| `dof_acc` | −2.5e−7 | `‖(q̇_t − q̇_{t−1})/0.02‖²` | 关节加速度 |
| `hip_action_limit` | −0.25 | 4 个 hip 的 `relu(\|a_hip\| − 2)²` 均值 | hip 残差接近 ±3 限幅 |
| `hip_neutral` | −20.0 | 4 个 hip 的 `d² + 3·relu(\|d\| − 6°)²` 均值，`d = q_hip − q_hip,ref` | hip 偏离参考，超过 6° 的部分加重 |
| `stand_still` | −1.0 | 四足零速静止时 `‖q − q_ref‖²`，其他时刻为 0 | 静止时保持参考站姿 |
| `limits` | −2.0 | 超出软限位（URDF 限位 × 0.9）的关节角之和 | 关节限位 |
| `fall` | −35.0 | 非超时终止时为 1 | 跌倒 |

**终止条件**：回合满 20 s 超时，或者跌倒。跌倒包括：机身、头、雷达、hip、thigh 或 calf 碰地；机身高度低于 0.16 m；`g_z > 0.5`（翻过竖直 30° 以上）；`|g_y| > 0.88`（侧倾过大）。

### AMP_mjlab Go2 资产和训练随机化

参考本地 `AMP_mjlab` 的 `Unitree-Go2-AMP-Flat` 配置（仓库 HEAD 为 `83ed8c9`）。将 `src/assets/robots/unitree_go2/xmls/` 中的机器人、场景 XML 和网格完整复制到 `go2_stand/xmls/`。机身名称改为 `trunk`，接触检测和原生 MuJoCo Sim2Sim 同步更新。训练仍使用站立任务的平地、速度指令和 51 维 Actor。

**执行器和接触**

`go2_stand/robot.py` 按参考任务的 `go2_constants.py` 配置位置执行器。电机转子惯量为 0.000111842 kg·m²，编译时用转子惯量乘减速比平方覆盖 XML 的默认 armature。令 ω = 2π × 10 rad/s，Kp = armature × ω²，Kd = 4 × armature × ω。

| 关节 | 减速比 | 折算惯量（kg·m²） | 力矩上限（N·m） |
|---|---:|---:|---:|
| hip、thigh | 6.33 | 0.004481386 | 23.7 |
| calf | 12.1536 | 0.016520181 | 35.5 |

软关节限位系数为 0.9，关闭自碰撞。足端标称摩擦系数 0.6，condim 为 3，solimp 为 (0.9, 0.95, 0.023)。场景求解器沿用站立任务的 elliptic 和 impratio 5。初始机身高度为 0.3141 m，初始关节角 0 / 0.82 / −1.64，也是关节位置观测的零点。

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

2026-12-24 之前的检查点是在手调关键帧参考和 1.8 Hz 步态时钟下训练的。它们仍能加载，但残差动作对应的参考已经变了，必须用新参考重新训练。

### 髋关节

四足静止、起身、落下和双足站姿的 hip 参考角均为 0°（AnyFlip 片段的 hip 在 ±0.002 rad 内，构建时置零）。四足行走时 hip 参考取自 TO：直行时在 ±0.02 rad 内，横移 0.6 m/s 时约 0.35 rad，原地转向时约 0.27 rad。每个 hip 的残差动作乘以 0.055 rad，动作限幅为 ±3，因此 PD 目标相对参考最多偏 ±9.45°。`hip_neutral` 按实际 hip 角相对参考的偏差惩罚，超过 6° 的部分额外惩罚。这样横移时可以用 TO 的外展，又不让 hip 自由漂移。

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