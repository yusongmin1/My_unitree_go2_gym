# G1 走跑与倒地恢复训练

本入口在本机 `supermimic_amp` 环境验证，使用 Python 3.11、mjlab 1.2.0、PyTorch 2.14.1 和 AMP_mjlab 自带的 rsl_rl。需要 CUDA 和本地 AMP_mjlab 源码与动作文件。训练直接导入该目录中的 G1 配置、执行器、随机化事件、延迟重置和 AMP 判别器。原项目的 `uv` 环境和 `mjlab_research` 用于原有训练入口。

## 启动与监控

在 SuperMimic 根目录运行。默认读取下方路径，也可以用 `--amp-root` 覆盖。

```bash
conda activate supermimic_amp
export AMP_MJLAB_ROOT="$HOME/lab/CodeGeeXProjects/AMP_mjlab"
python -u src/supermimic/scripts/train_amp.py --num-envs 2048
```

默认按时间在 `logs/amp_wm/` 下创建目录。每 4 个控制步更新一次，世界模型每轮取 6 批、每批 2048 条 12 步序列。回放达到 320 帧后，策略开始在世界模型中展开 32 步（0.64 秒），通过 BPTT 更新，在预测末端用 Critic 估计长期回报。Critic 只在训练中使用。默认总预算为每个环境 240 万控制步。没有 PPO、策略比率裁剪或参考动作残差。

本次在 `logs/amp_g1_motion/` 从零开始训练，策略、世界模型、判别器和优化器均重新初始化。PLAY 和 Sim2Sim 默认读取该目录中的 `latest.pt`。本次后台训练由用户级 systemd 服务管理。查看日志、指标和状态可分别使用以下命令。

```bash
tail -f logs/amp_g1_motion/train.log
tensorboard --logdir logs/amp_g1_motion
systemctl --user status supermimic-amp_g1_motion.service
```

如需停止本次任务，运行 `systemctl --user stop supermimic-amp_g1_motion.service`。首轮策略更新后保存 `latest.pt`，此后每 250 轮和每次评估后原子替换，每 5000 轮另存一个快照。停止后可在新日志目录续训。模型、优化器、步数和课程进度从检查点恢复，仿真和回放重新初始化，`--steps` 指累计目标步数。

```bash
python -u src/supermimic/scripts/train_amp.py --resume logs/amp_g1_motion/latest.pt
```

## 按实测表现切换课程

初始探索噪声标准差为 0.20，在 12 万控制步内降到 0.08。本项目将 AMP_mjlab 的线速度跟踪 `std` 调为 0.5，角速度跟踪 `std` 保持 1.0，二者权重均为 1.0。跟踪奖励按 `exp(-平方误差 / std²)` 计算。具体参数记录在训练目录的 `config.json` 中。

站立、走跑共用速度跟踪奖励。已去掉额外的骨盆高度奖励、全身默认姿态偏差、动作幅度和零指令水平漂移惩罚。保留 AMP 的髋关节偏差和相邻动作变化惩罚。只有进入延迟重置的倒地恢复状态时，才启用骨盆高度奖励（`std=0.3`，最高 3.5），同时关闭速度跟踪。

| 阶段 | 常规环境零速度命令概率 | 前向速度范围（m/s） | 恢复环境目标占比 | 晋级条件 |
|---|---:|---|---:|---|
| balance | 50% | 0.2 到 1.0 | 0 | 站立达标 |
| walk | 30% | −0.5 到 1.5 | 0 | 站立、步行达标 |
| run | 20% | −0.5 到 3.0 | 0 | 站立、步行、跑速跟踪达标 |
| recovery | 15% | −1.5 到 3.5 | 10%、20%、30%、40% | 三项均达标才再升一档 |

训练中 75% 的环境保留上表的命令采样和 20 秒时限。其余 25% 使用短回合，专门补充走跑中的状态和动作。这些环境与倒地恢复环境互斥，每局从 WalkandRun 的前进帧初始化，前进指令取该帧沿骨盆朝向的水平速度。前两阶段只取 0.35 到 1.0 m/s 的步行帧，从 run 阶段开始一半取 1.3 到 2.5 m/s 的跑步帧。短回合在 48 到 80 个控制步后超时，按原有方式屏蔽跨重置序列。动作库只提供初始状态，之后的 PD 目标由策略直接输出。评估与 PLAY 不使用短回合。

世界模型的监督训练额外拟合仿真测得的骨盆三轴线速度，误差归一化尺度 0.1 m/s。策略奖励没有增加。日志中的 `Loss/root_vel` 为速度均方误差，`wm/forward_windows` 是平均前进速度超过 0.3 m/s 的训练窗口比例，`sim/forward_fraction` 和 `sim/single_support` 分别记录训练时前进帧与单脚接触的占比。以上统计含运动初始化和探索噪声，自主起步能力以独立评估为准。

此前固定旧策略第 25026 步的权重，在 1024 个环境中对照两种采样方式。第 900 个采集步抽取 8192 个窗口，前进窗口占比从 0.90% 提高到 19.87%。旧训练第 26002 步的站立、步行和跑速测试分别通过 64、0、0 个环境，新训练第 26001 步三项均通过 64 个环境。新训练同时改了采样、速度监督和初始化，未分别测量三者对最终通过率的贡献。

每 2000 个控制步（`--probe-interval`）进行一次独立的 MuJoCo 评估，每项 64 个环境，从默认站姿出发，保留物理随机化和电机延迟，关闭上拉、推扰、探索和传感器噪声。每次持续 5 秒，要求全程无重置、骨盆高度高于 0.58 m、骨盆竖直轴朝上分量大于 0.75。后 4 秒的平均水平速度误差须低于对应阈值。

| TensorBoard 指标 | 目标速度（m/s） | 误差上限（m/s） | 达标比例 |
|---|---:|---:|---:|
| `probe/stand` | 0 | 0.20 | 80% |
| `probe/walk` | 0.6 | 0.35 | 70% |
| `probe/run` | 2.0 | 0.70 | 60% |

连续两次达标才晋级，未通过时继续训练当前阶段。跑速测试衡量速度跟踪和稳定性，未单独检查腾空步态。阶段切换时保存 `start_阶段名.pt`。实际恢复资格在各环境下次重置时调整，`sim/recovery_fraction` 可能暂时低于 `curriculum/target_recovery`。常规环境中，前三阶段非恢复环境分别有 75%、50%、40% 的概率从默认站姿启动，其余由 WalkandRun 初始化。恢复阶段非恢复环境仍有 35% 的默认站姿初始化。AMP 判别器按当前课程的目标占比混合 Recovery 专家样本。

## 控制与学习

- 使用 G1 29 自由度平地配置。策略只读取四帧传感器、速度命令与上次动作，输出 29 维动作。目标为默认关节角加逐关节缩放的策略输出，随后由 AMP 的位置动作处理编码器偏置。没有叠加动作库姿态、额外控制器或力矩残差。
- 保留 Unitree PD、同向和反向力矩速度包络、静动摩擦、0 到 3 个物理步的随机延迟。启用足底摩擦、躯干质心和附加质量、全身质量、编码器偏置、PD 增益、电机强度、初始关节扰动及观测噪声。质量随机化沿用 AMP 的质量变化方式，惯量不随之缩放。关闭 `push_robot`。
- 使用 WalkandRun 与 Recovery 进行初始化及相邻帧 AMP 判别器训练。任务奖励与风格奖励占比为 75% 和 25%。策略梯度通过冻结参数的世界模型和判别器回传。世界模型中按 G1 腰部运动学计算躯干跟踪、恢复高度、漂移及关节等项，使用平滑的终止概率。脚滑、脚部朝向与间距、自碰撞和俯卧撑地奖励由仿真标签监督的网络近似。短期预测期间保持起始速度指令。
- 恢复阶段逐步增加至 40% 环境从恢复库采样，骨盆低于 0.5 m 或倾斜超过 70° 时允许连续 250 步恢复。连续倒地第 125 步有 80% 概率触发躯干世界系 +Z 辅助，持续至多 50 步。恢复、重置或辅助到期即清除。首次进入恢复阶段时开启 300 N 辅助，此后每 12000 个控制步下降 20 N，18 万步后为零。
- 仿真在每次积分前读取实际躯干外力，将 Fz / 300、上次动作和随机化参数逐步存入世界模型输入。世界模型学习外力对状态转移的作用。预测时按模拟的倒地计数和剩余辅助时长更新外力。随机延迟的影响通过上次动作与当前动作学习，未显式预测各电机每个子步的延迟抽样。策略不读取外力、随机化参数或计数器。
- `sim/force_N` 是当轮仿真的最大上拉力，`wm/assisted_fraction` 是世界模型训练批次中带辅助的转移比例。`sim/recovery_exit` 和 `sim/unaided_exit` 统计每步退出倒地条件的比例，短暂越过阈值也会计入。请用下方评估判断站稳情况。

## 可视化回放

在项目目录中使用 `supermimic_amp` 环境。脚本启动时读取一次 `logs/amp_g1_motion/latest.pt`，用训练好的策略直接控制 MuJoCo 中的 G1。训练可同时继续。查看更新后的权重需要重新启动回放，也可以用 `--checkpoint 路径` 指定快照。

```bash
# 零速度站立
python src/supermimic/scripts/play_amp.py --vx 0

# 从站姿出发，默认前进 0.6 m/s
python src/supermimic/scripts/play_amp.py

# 给定前向、横向速度和偏航角速度
python src/supermimic/scripts/play_amp.py --vx 1.0 --vy 0 --yaw-rate 0.25

# 从倒地帧启动，默认速度指令为零，无上拉
python src/supermimic/scripts/play_amp.py --mode recovery

# 演示辅助起身，连续倒地 125 步时必定触发 300 N 上拉，至多持续 50 步
python src/supermimic/scripts/play_amp.py --mode recovery --assist

# 浏览器回放，打开终端显示的本地地址
python src/supermimic/scripts/play_amp.py --viewer viser
```

原生窗口中，回车重置、空格暂停或继续、减号和等号调速、暂停时右箭头单步。Viser 中可在 Commands → Twist 勾选 Enable，用滑块调节速度。两种回放都保留 PD、电机包络、随机延迟和物理参数随机化，关闭随机推扰、观测噪声和动作探索噪声。带辅助的回放仅用于检查上拉过程。

## 无辅助起身评估

```bash
python src/supermimic/scripts/train_amp.py --eval-recovery logs/amp_g1_motion/latest.pt --num-envs 256 --seed 123
```

评估保留训练时的随机化和传感器噪声，关闭推扰、上拉和动作探索噪声，速度指令置零。从 Recovery 中抽帧，只计初始骨盆高度低于 0.4 m 且倾斜超过 60° 的环境，每个环境仅计首次尝试。在 5 秒内连续 0.5 秒满足骨盆高度超过 0.64 m、骨盆上轴与竖直方向点积大于 0.9、竖直速率低于 0.5 m/s、至少一脚触地，即算成功。结果写入评估目录的 `recovery.json`。

## G1 Sim2Sim 独立 MuJoCo 仿真

在项目根目录用 `supermimic_amp` 运行。仿真以 AMP_mjlab 的 `scripts/sim2sim_gamepad.py` 为参考，默认加载同一份 `src/assets/robots/unitree_g1/xmls/scene_g1.xml`。用 `--amp-root` 或 `AMP_MJLAB_ROOT` 指定其他 AMP_mjlab 路径，`--xml` 可换成含地面、浮动基座和 29 个单位传动电机的 G1 场景。

```bash
conda activate supermimic_amp
python src/supermimic/scripts/sim2sim_gamepad.py
```

默认每次启动加载一次 `logs/amp_g1_motion/latest.pt`，用 CPU 推理，无需停止训练。`--checkpoint` 和 `--policy` 均可指定文件。默认优先使用 USB 手柄，没有手柄时自动打开键鼠控制面板。即使已经连接手柄，也可用 `--virtual-pad` 开启面板。键盘输入需要让 G1 控制面板获得焦点。

| 操作 | 实体手柄 | 键盘 |
|---|---|---|
| 前进、后退 | 左摇杆上下 | W、S |
| 左右平移 | 左摇杆左右 | A、D |
| 左右转向 | 右摇杆水平或方向键 | Q、E |
| 降低、提高速度上限 | LB、RB | [、] |
| 重置到站姿 | B | R |
| 随机切换到静止倒地姿态 | Y | F |
| 退出 | A+B | Esc |

实体摇杆沿用 AMP_mjlab 的 G1 Sim2Sim 映射，默认在 0.15 死区外直接线性调速，保持偏转即可保持对应指令，回中清零。前进上限默认 3.5 m/s，前推读数 0.32、0.49、0.66、0.83 分别对应 0.7、1.4、2.1、2.8 m/s。LB/RB 或方括号每次调整上限 0.5 m/s，范围为 0.5 到 3.5 m/s。后退上限按前进上限的 1.5/3.5 缩放。横移和转向独立调节，最大分别为 0.5 m/s 和 1.57 rad/s。训练时前后速度超过 1 m/s 会关闭横移，独立仿真允许同时给出这两个指令。

按键盘方向控制键 1 秒达到满值。按住面板底部滑条可连续选择前后速度，左侧后退、右侧前进，松开恢复手柄或键盘输入。需要限制快速推杆时的加速幅度可指定 `--ramp-time 0.4`。

MuJoCo 窗口右上角显示前后轴偏转量 `Stick fwd`、速度上限 `Speed cap`、目标速度 `Target vx` 和机身坐标系实测速度 `Actual vx`。默认轴号为 `--lateral-axis 0 --forward-axis 1 --yaw-axis 3`。画面上层箭头为目标速度和转速，下层为实测值。

自然倒地后继续推理和物理仿真，`FALLEN` 仅作提示。按 Y 或 F 在当前位置换成静止倒地姿态，保留仿真时间、观测历史和电机延迟队列。可松开摇杆观察零指令下能否自行起身。按 B 或 R 才重置为站姿。交互模式默认不限时，`--steps` 仍可设置总步数。

```bash
# 键鼠面板和手柄，初始前进速度上限 1 m/s
python src/supermimic/scripts/sim2sim_gamepad.py --virtual-pad --max-speed 1

# 缩小摇杆死区至 5%，前进上限 1 m/s
python src/supermimic/scripts/sim2sim_gamepad.py --max-speed 1 --deadzone 0.05

# 固定速度，依次为前进、左移、逆时针偏航，单位为 m/s、m/s、rad/s
python src/supermimic/scripts/sim2sim_gamepad.py --command 0.6 0 0
python src/supermimic/scripts/sim2sim_gamepad.py --command 2 0 0

# 从 Recovery 库中抽取倒地姿态，初速度为零，关闭上拉
python src/supermimic/scripts/sim2sim_gamepad.py --mode recovery --no-gamepad --seed 42

# 无窗口快速验证，500 个控制步对应 10 秒
python src/supermimic/scripts/sim2sim_gamepad.py --headless --command 0.6 0 0 --steps 500

# 导出当前检查点的策略网络及关节参数，随后用 ONNX Runtime 运行
python src/supermimic/scripts/sim2sim_gamepad.py --export-onnx logs/amp_g1_motion/sim2sim.onnx
python src/supermimic/scripts/sim2sim_gamepad.py --policy logs/amp_g1_motion/sim2sim.onnx --virtual-pad
```

导出会更新指定的 ONNX 文件。导出文件固定在当时的训练步数，输入 `obs` 形状为 `[1,384]`，输出 `actions` 形状为 `[1,29]`，包含观测缩放和动作裁剪。导出后可以直接在 AMP_mjlab 原脚本中用 `--policy` 加载。两边采用的电机模型不同，轨迹会有差异。独立运行本脚本导出的 ONNX 只需要 MuJoCo、NumPy、onnxruntime 和场景文件及网格资源，交互控制另需 pygame，倒地姿态另需 Recovery 数据。加载训练检查点与导出还依赖训练环境及 AMP_mjlab 源码。

控制频率固定为 50 Hz，默认每 4 个 0.005 秒的物理步推理一次。按关节名称映射，4 帧历史均按时间排列。位置目标为默认关节角加逐关节缩放后的策略输出。使用名义 PD 增益、转子惯量、双向力矩速度包络、静动摩擦和按电机组随机的 0 至 3 步指令延迟。可用 `--no-delay` 禁用延迟。无参考动作残差、推扰和上拉辅助，不加载训练中的其他域随机化。倒地启动采用静态姿态，与训练评估中保留动作速度的起点不同。
