# Go2 · Walk These Ways

独立的 mjlab 任务 `Mjlab-Walk-These-Ways-Unitree-Go2`。按照 [Margolis 与 Agrawal 的论文](https://arxiv.org/pdf/2212.03238) 和[作者发布的训练实现](https://github.com/Improbable-AI/walk-these-ways) 在 MuJoCo-Warp 平地环境训练一个可调步态的策略。沿用本工作区 `go2_stand` 内的 Unitree Go2 XML、网格与折算转子惯量，副本位于 `go2_wtw/xmls/`。不依赖站立任务、Go1 权重或实机。

## 使用

在本机项目目录执行。已有独立的 `.venv`，通过系统站点包使用 Miniconda 的 CUDA 版 PyTorch。

```bash
cd "/home/zju/Documents/ChatGPT/New project/go2_wtw"
./status.sh
tail -f logs/train.log
.venv/bin/python play.py
.venv/bin/python evaluate.py
.venv/bin/python -m tensorboard.main --logdir logs/rsl_rl/go2_wtw --host 127.0.0.1
```

回放、评估自动选用最新的完整检查点，均可传入 `--checkpoint 路径/model_250.pt`。回放默认使用 Viser，打开终端给出的本地地址，在 Commands 下的 Go2 Walk These Ways 面板选择步态并调节速度与姿态。Auto 恢复随机指令。速度归零时仍按步频踏步。`--viewer native` 可以使用原生窗口，手动控制面板仅在 Viser 提供。

在其他 Linux 主机上先准备 Python ≥3.11 和支持 CUDA 的 PyTorch，再创建虚拟环境并安装本项目。单元测试可在 CPU 上运行。

```bash
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest -v test_task test_sim
```

## 训练与续训

`./train.sh` 在前台从头训练。`./start.sh` 通过 systemd 用户服务在后台启动同一任务，标准输出写入 `logs/train.log`。两者任选其一。已有训练时不需要再次启动。临时服务名为 `go2-wtw-training`，可用 `systemctl --user stop go2-wtw-training` 停止。关机后需要手动续训。

```bash
# 小规模验证，使用单独的日志目录
./train.sh --log-root logs/check --env.scene.num-envs 128 --agent.max-iterations 4

# 从最近的检查点继续，追加 1000 轮
./start.sh --agent.resume True --agent.max-iterations 1000
```

默认 4096 个环境、每轮 21 步、30000 轮，共 25.8 亿步。物理频率 200 Hz，控制频率 50 Hz，回合 20 秒。PPO 使用 5 个 epoch，每个 epoch 4 个小批次，折扣 0.99，GAE 0.95，裁剪 0.2，熵权重 0.01，初始学习率 0.001。使用折扣回报的运行标准差缩放奖励。每 250 轮和最后一轮保存检查点到 `logs/rsl_rl/go2_wtw/<运行目录>/`。恢复时加载策略、价值网络、估计器、优化器、回报统计和课程网格，仿真环境重新初始化。日志及检查点不随代码分发。

## 策略及步态

每 4 秒重采样指令，在同一回合内保持公共相位连续。任务输入为机身前向速度、左向速度和偏航角速度。行为输入为三项相位偏移、步频、躯干高度、俯仰角、站宽、摆动足最高离地高度。后五项均匀采样区间依次为 1.5–4 Hz、0.1–0.45 m、±0.4 rad、0.05–0.45 m 和 0.03–0.25 m。极端组合可能超出 Go2 的运动能力。

| 模式 | 三项偏移 | 同相的腿 |
| --- | --- | --- |
| Pronk 同步跳 | 0, 0, 0 | 四腿同步 |
| Trot 小跑 | 0.5, 0, 0 | 左前和右后，右前和左后 |
| Bound 前后跳 | 0, 0.5, 0 | 两前腿，两后腿 |
| Pace 侧对步 | 0, 0, 0.5 | 两左腿，两右腿 |

按[开源代码的足端时钟](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)和论文的步态命名，FL、FR、RL、RR 分别使用相位增量 `(a+b+c, b, c, a)`，周期取模。直接使用论文附录 D 的印刷公式会使 Bound 与 Trot 的对角腿分组重复。支撑占比为 0.5，用高斯累积分布平滑接触目标。

Actor 输入按时间从旧到新堆叠 30 帧，每帧 54 维。下标从 0 开始。

| 下标 | 数值 |
| --- | --- |
| 0–2 | 机身坐标系下的重力方向 |
| 3–14 | 关节相对默认角，训练时包含编码器偏置 |
| 15–26 | 关节速度 × 0.05 |
| 27–37 | 3 个任务与 8 个行为指令，缩放见 command.py |
| 38–49 | 上次执行的动作，尚未转换为关节角 |
| 50–53 | 四足相位正弦 |

估计器用 256、128 两个隐藏层从历史预测三轴机身线速度和摩擦系数，在每轮 PPO 后用仿真真值做监督更新。Actor 将预测值与历史拼接，经过 512、256、128 隐藏层和 ELU，输出 12 个动作。Critic 使用 66 维当前状态，末四维是监督标签。关节按每腿 hip、thigh、calf 排列，目标角是默认值 (0, 0.82, −1.64) 加上动作乘 (0.125, 0.25, 0.25)，单位 rad。位置执行器 Kp=20、Kd=0.5，力矩上限分别为 23.7、23.7、35.5 N·m。

## 训练随机化与观测噪声

随机化配置参考 `go2_stand` 任务，并保留 Walk These Ways 原有的重力扰动和足端接触阻尼随机化。`play=True` 的回放和评估关闭全部随机化、动作延迟和观测噪声。

| 时机 | 参数和分布 |
| --- | --- |
| 环境初始化 | 机身质量加均匀偏移 ±1 kg，12 个 hip、thigh、calf 连杆质量分别乘均匀倍率 0.9–1.1 |
| 环境初始化 | 每个关节的 Kp、Kd 各自独立乘 0.9–1.1 的对数均匀倍率 |
| 环境初始化 | 每个电机独立采样均匀扭矩倍率 s ∈ [0.9, 1.1]，作用于限幅后的输出 |
| 环境初始化 | 四足共享摩擦系数，均匀采样 0.3–1.2 |
| 环境初始化 | 各关节编码器偏置 ±0.01 rad |
| 环境初始化 | 机身质心沿 x、y、z 各偏移 ±0.025 m |
| 环境初始化 | 每台机器人四足接触阻尼比均匀采样 0.7–1.0，以近似回弹差异 |
| 每次复位 | 在初始站姿上给各关节添加 ±0.1 rad 均匀扰动，初始关节速度为零 |
| 每隔 4–6 s | 线速度推扰 x、y、z 分别为 ±0.5、±0.5、±0.2 m/s，角速度推扰 roll、pitch、yaw 分别为 ±0.52、±0.52、±0.78 rad/s |
| 每隔 4 s | 所有环境统一更新重力向量，x、y 在 ±1 m/s² 内均匀采样，z 在 −10.81 至 −8.81 m/s² 内均匀采样 |
| 每个物理步 | 位置目标延迟均匀抽取 0–3 个物理步，每步 5 ms，即 0–15 ms。策略周期为 20 ms |

训练时 Actor 观测中的重力投影加 ±0.05、关节位置加 ±0.01 rad、关节速度加 ±0.5 rad/s（乘 0.05 后为 ±0.025）的独立均匀噪声。任务与行为指令和上一步动作不加噪声，Critic 使用干净观测。Actor 输入不含陀螺仪，因此没有陀螺仪噪声项。

## 实现差异与评估

- 复现范围为平地 MoB 训练、交互切换和定量评估。未覆盖原论文的 Go1 实机、随机平台、外力对比及无步态基线。
- 每个步态有独立的前进速度和偏航角速度网格，初始均为 ±1，最大分别为 ±3 m/s、±5 rad/s，格宽均为 0.5。横向速度独立采样 ±0.6 m/s。完整指令段的平移、偏航、摆动受力、支撑速度分数达到 0.8、0.7、0.95、0.95 后，邻近格权重增加 0.2。无效短段和跌倒重置不触发扩展。
- 采用[作者的接触与摆高奖励写法](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)，并按 Go2 几何调整 Raibert 落足目标。奖励为速度跟踪分数乘以 `exp(-辅助代价 × dt / 0.02)`，再由 mjlab 乘 dt。与论文表 1 的部分权重有差别，具体见 `objectives.py`。
- 训练随机化参考 `go2_stand`，覆盖负载、PD 增益、驱动强度、编码器偏置、质心偏移、摩擦、足端接触阻尼、控制延迟、重力、复位扰动和推扰，详见上文。
- `evaluate.py` 并行运行 72 组指令，默认每组 5 秒，首秒只计入存活时间。每组只有一次确定性试验。CSV 默认保存在检查点旁。表中包含实测速度、机身高度、俯仰、站宽、最高足底离地间隙、四足接触匹配率、各关节机械功率绝对值之和及首次跌倒前时长。接触匹配率按四足逐帧平均，始终四足站地也能达到约 50%。跌倒后的数据不参与统计，有效帧为空时标为 NaN。可用 `--steps 1000` 测 20 秒，用 `--output 路径.csv` 指定输出位置。

## 本次运行

当前训练目录是 `logs/rsl_rl/go2_wtw/2026-12-22_14-43-04_go2_mob/`。其中 `model_250.csv` 是第 250 轮的早期结果，72 组中有 71 组在 5 秒内未跌倒。3 Hz、目标前进 1 m/s 时，Trot、Bound、Pace 的实测前进速度分别为 0.742、0.732、0.773 m/s，接触匹配率分别为 57.7%、57.5%、54.9%。Pronk 在 0.92 秒跌倒，未进入稳态统计。这一轮尚不能证明四种步态都已学会。

本次运行单独启动了临时服务 `go2-wtw-final-eval`，等待完整的 `model_29999.pt` 写入后执行同样的 72 组测试，结果记入同目录的 `model_29999.csv` 和 `final_eval.log`。训练中断或机器重启后此服务不会自动续接。其他训练可用 `.venv/bin/python evaluate.py` 单独评估。
