# Go2 运动中的跳远和空翻

本项目在 Go2 平地仿真中实现了 [State Estimation Transformers for Agile Legged Locomotion](https://arxiv.org/pdf/2410.13496) 的两阶段训练方法，并增加轨迹引导。每套策略都能在同一回合里从小跑切换到对应特技，随后恢复速度跟踪。三个任务使用独立权重。侧翻支持左右两个方向。切换任务需要换模型。

| 参数 | mjlab 任务 | 轨迹 |
| --- | --- | --- |
| RJ | Mjlab-SET-RJ-Unitree-Go2 | go2_longjump_0p7 |
| RB | Mjlab-SET-RB-Unitree-Go2 | go2_backflip_twostep |
| RS | Mjlab-SET-RS-Unitree-Go2 | go2_sideflip_0428 和镜像 |

## 使用已训练模型

在项目根目录执行以下命令。其他环境先按 [README](../README.md) 安装项目并将权重放回对应路径。使用单张 CUDA 显卡。

```bash
cd "/home/zju/Documents/ChatGPT/New project/go2_stand"
.venv/bin/python scripts/agile.py play RJ --set
.venv/bin/python scripts/agile.py play RB --set
.venv/bin/python scripts/agile.py play RS --set
```

每次运行一条。在终端给出的 Viser 地址打开场景，在 Go2 面板设置 vx，建议从 0.5 m/s 开始。等步态稳定后点击 Trigger。RS 可先勾选 Mirror RS。动作结束前重复触发会被忽略。勾选 Auto commands 可随机切换。手动操作时先关闭它。高度滑块控制目标质心高度，当前轨迹只覆盖有限高度，无法保证命中任意设定。

默认选对应实验最新目录中编号最大的 model 文件。加 `--set` 会在同目录加载匹配的 SET。省略时使用仿真真值，可作对照。要固定版本，加 `--checkpoint 路径/model_249.pt`。用 `--estimator 另一模型路径` 可代替 `--set` 做跨任务测试。普通站立模型虽然也是 51 维，输入语义和动作缩放不同，不可混用。

| 任务 | 本次评测目录，均位于 logs/rsl_rl 下 |
| --- | --- |
| RJ | go2_set_rj/2026-12-22_13-44-28_calibrated |
| RB | go2_set_rb/2026-12-22_13-40-44_stride |
| RS | go2_set_rs/2026-12-22_13-41-13_calibrated |

每个目录使用 `model_249.pt` 和 `set_model_249.pt`。logs 由 Git 忽略。旧 pilot 及早期 RB calibrated 目录是调试版本。

## 复训和验证

```bash
.venv/bin/python -m unittest -v test_agile test_task test_controls
for skill in RJ RB RS; do
  scripts/train_agile.sh "$skill" --env.scene.num-envs 2048 --agent.max-iterations 250
  .venv/bin/python scripts/agile.py benchmark "$skill" --envs 128 --steps 750 --batch 192 --updates 1200
done
```

训练脚本默认 5000 轮，上方使用本次短训的 250 轮。PPO 配置和判别器状态随检查点保存。benchmark 固定当前教师，采集仿真数据训练 SET，然后分别用真值和自回归估计做独立闭环测试。RS 自动覆盖两个方向。benchmark 和 fit 重新训练时会替换对应的 SET 文件，可用 `--estimator 新路径` 单独保存。

```bash
# 也可以拆开执行
.venv/bin/python scripts/agile.py fit RS --envs 128 --steps 750 --seed 74 --batch 192 --updates 1200
.venv/bin/python scripts/agile.py eval RS --envs 128
.venv/bin/python scripts/agile.py eval RS --set --envs 128 --mirror
MUJOCO_GL=egl .venv/bin/python scripts/agile.py eval RJ --set --envs 1 --video logs/agile/jump.mp4
```

## 本机仿真结果

每组 128 个并行环境，初始关节角随机扰动 ±0.1 rad，前进指令在 0.35 到 0.65 m/s 间均匀取值。采集种子 74，评测种子 73。固定在第 2 秒触发，动作结束后再观察 2 秒。训练和评测使用同一平地模型。完整日志见 `logs/agile/{RJ,RB,RS}_benchmark.log`。

| 动作 | 真值通过 | SET 通过 | SET 高度 RMSE | SET 前进速度 RMSE | 动作前 / 恢复后平均世界系 vx |
| --- | ---: | ---: | ---: | ---: | ---: |
| 跳远 | 128/128 | 128/128 | 1.94 mm | 0.030 m/s | 0.529 / 0.524 m/s |
| 后空翻 | 123/128 | 124/128 | 2.73 mm | 0.046 m/s | 0.322 / 0.295 m/s |
| 侧空翻 | 128/128 | 128/128 | 1.93 mm | 0.032 m/s | 0.484 / 0.488 m/s |
| 镜像侧空翻 | 125/128 | 120/128 | 2.80 mm | 0.031 m/s | 0.484 / 0.484 m/s |

完整通过要求触发前 0.6 秒和最后 1 秒平均世界系 vx 均超过 0.1 m/s，质心高度达到目标减 2 cm，连续腾空至少 0.1 秒，足端落地且姿态恢复，最后 1 秒保持直立，全程没有重置。跳远要求动作窗口内向前位移至少 0.35 m 且无倒置。空翻要求检测到倒置且对应机体系角速度积分与指定方向一圈的偏差小于 1.25 rad。恢复后速度只统计未终止的回合，估计误差统计首次终止前的帧。

跳远的动作窗口平均前移 0.826 m，包含准备和恢复阶段。场景没有障碍物。后空翻窗口平均后移 0.442 m，侧空翻前向位移很小。以上是单个触发时刻和一组速度的仿真结果，不能推断任意相位、扰动或实机的通过率。未做实机部署。

## 方法和复现边界

- 轨迹副本在 `go2_stand/motions`，含 33 段 TO 站立和小跑、4 段特技。原始文件未改动。控制频率 50 Hz，关节顺序 FL、FR、RL、RR，每腿髋、大腿、小腿。四元数为 wxyz。
- 第一阶段用 PPO 学习 12 维关节位置残差。AMP 在同一轨迹内取连续两帧，每帧 42 维，含机身角速度、投影重力、关节位置和速度、相对躯干原点的足端位置。专家样本中小跑与特技各半。样式奖励在 PPO 收集阶段加入，日志中的环境奖励单独统计。
- 观测再加入 5 维指令和 4 维特权量。指令为 vx、vy、偏航角速度、目标质心高度和起跳信号。特权量为整机质心高度及机身坐标系下的躯干三维线速度。信号达到阈值或超时后清零，轨迹继续执行到恢复段。
- 第二阶段冻结教师，在仿真里采集轨迹。SET 使用 20 帧、6 层、4 头、128 维隐藏层。每帧的观测和特权量交错编码，因果遮罩保证预测看不到当帧特权量和未来帧。训练采用标准化均方误差，扰动和遮蔽部分历史特权量。采样不跨重置。闭环只回填预测，起跳信号清零也使用估计高度。
- Go2 适配使用 MuJoCo 和 mjlab，保留 Go2 的力矩上限。默认用前后小跑片段插值，特技使用逆动力学估计 PD 目标与离线优化的起跳修正。起跳和飞行阶段降低学习残差的权重。策略、轨迹和动作处理器需一起使用。可用训练参数 `--env.commands.cmd.guided False` 关闭参考动作，再给 fit、eval、play 添加 `--unguided`。此模式仍保留模仿奖励，未评测其收敛性。
- 训练使用与站立任务相同的域随机化：电机 Kp、Kd 和力矩 ±10%，机身质量 ±1 kg，腿部质量 ±10%，足端摩擦 0.3 到 1.2，编码器偏置 ±0.01 rad，质心偏移 ±2.5 cm，0 到 15 ms 执行器延迟，每 4 到 6 秒随机推一次。摩擦和延迟在前 3000 轮从标称值线性放宽到满范围。策略观测的角速度、重力、关节位置和速度加均匀噪声。AMP 判别器和 critic 读不加噪的副本。
- 起跳到最高点后的残差系数下限为 0.6（`--env.commands.cmd.residual-floor`）。原来 0.035 时这段约 1.1 秒基本是开环回放，开全部随机化后空翻 79% 摔倒且训练不收敛。
- 任务奖励参考论文表 I，并增加参考姿态跟踪、关节限位与摔倒惩罚。采用速度和高度课程。没有实现 Cyberdog2 力矩课程、独立起身控制器或论文的全部基线。摔倒会结束回合。
- `pd_offsets.npz` 保存分段样条搜索得到的 PD 目标修正。RB 教师训练时使用静止起步校准，随后针对小跑起步再优化，SET 采样和评测使用优化后的修正。当前复训默认从已改进的修正开始，结果可能有差别。可选执行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/calibrate_agile.py`，用 SciPy 和原生 MuJoCo 重新校准到 `logs/agile/pd_offsets.npz`，保留打包数据。加 `--from-scratch` 也会重新搜索静止起步后空翻。
