# Go2 世界模型训练与 Sim2Sim

在项目根目录使用 `conda activate supermimic_amp`。Go2 的入口统一加 `--task go2`，权重和训练记录保存在 `logs/amp_go2/`。每次启动仿真时读取一次 `latest.pt`，可以在训练过程中独立运行。

## Sim2Sim

```bash
# 实体手柄，没接手柄会出现键鼠面板
python src/supermimic/scripts/sim2sim_gamepad.py --task go2

# 同时打开键鼠面板
python src/supermimic/scripts/sim2sim_gamepad.py --task go2 --virtual-pad

# 固定前进速度或测试侧移
python src/supermimic/scripts/sim2sim_gamepad.py --task go2 --command 0.6 0 0
python src/supermimic/scripts/sim2sim_gamepad.py --task go2 --command 0 0.5 0

# 从随机倒地姿态启动，零指令，无上拉
python src/supermimic/scripts/sim2sim_gamepad.py --task go2 --mode recovery --no-gamepad --seed 42

# 从当前检查点导出独立 ONNX 策略并回放
python src/supermimic/scripts/sim2sim_gamepad.py --task go2 --export-onnx logs/amp_go2/go2.onnx
python src/supermimic/scripts/sim2sim_gamepad.py --task go2 --policy logs/amp_go2/go2.onnx
```

左摇杆按偏转量连续调节前后与横移，右摇杆水平转向，默认死区 0.15。LB/RB 调节前后速度上限。Y 在原地切换到倒地姿态，保留时间和控制历史。倒地后策略继续输出，B 重置为站姿，A+B 退出。键鼠面板对应 WASD、Q/E、方括号、F、R 和 Esc。使用 `--headless --steps 500` 可快速运行 10 秒仿真。

使用 AMP_mjlab 的 Go2 平地 XML、12 关节原生位置 PD、按电机组随机的 0 至 3 个物理步延迟。控制频率 50 Hz，物理频率 200 Hz。目标角为默认角度加逐关节缩放后的动作，无参考动作残差。四帧观测共 180 维，每帧依次为角速度、重力投影、速度指令、相对关节角、关节角速度和上次动作。Sim2Sim 无推扰、上拉或观测噪声。默认用标称电机和摩擦参数。

## 训练与监控

```bash
# 新训练使用空目录，当前任务运行时无需重复执行
python -u src/supermimic/scripts/train_amp.py --task go2 --num-envs 2048 --log-dir logs/amp_go2_new

# 查看本次后台任务
systemctl --user status supermimic-amp_go2.service
tail -f logs/amp_go2/train.log
tensorboard --logdir logs/amp_go2

# 从已保存的检查点续训到新的目录
python -u src/supermimic/scripts/train_amp.py --task go2 --resume logs/amp_go2/latest.pt --log-dir logs/amp_go2_resume

# 无辅助起身独立评估
python src/supermimic/scripts/train_amp.py --task go2 --eval-recovery logs/amp_go2/latest.pt --num-envs 256 --seed 123
```

用 `--amp-root` 指定 AMP_mjlab 根目录，用 `--to-dir` 指定 TO 的 `datasets` 目录。默认使用 `~/TO/datasets` 内 50 Hz、49 维的 Go2 站立和 trot 数据。本机共 25 段，按文件内的 MotionWeight 抽样。先将 xyzw 转换为 wxyz，再按关节名称对齐 FL、FR、RL、RR。AMP 判别器只取同一片段的相邻关节位置和速度，排除其他机器人、其他步态及合成倒地姿态。

每个片段的世界系线速度先转换到机身航向系，再按平均运动方向采样连续速度。前后、横移、偏航上限分别为 ±2 m/s、±1 m/s、±2 rad/s。站立输出零指令，斜移和转弯保留片段的分量比例。上限是训练目标，部分指令超过原始示范速度。常规指令每 3 至 8 秒更新。

### 从站姿学起步

刚开始训练时，一半环境从默认站姿启动。常规指令抽样时，60% 专练 0.35 至 0.85 m/s 直行，15% 专练站立，25% 按原有全方向分布采样。原分布也有站立和前进。另两组环境只用 TO 帧初始化，之后的每一步都由策略直接控制。

| 恢复比例 | 直行短回合 | 全库短回合 | 常规指令中专练直行的比例 |
| --- | --- | --- | --- |
| 0% | 40% | 10% | 60% |
| 10% | 20% | 17.5% | 30% |
| 20% 至 40% | 0% | 25% | 0% |

直行组从身体直立、沿航向速度在 0.4 至 1.1 m/s 内的前进 trot 帧启动，指令匹配该帧的实际前进速度，初始关节角扰动为 ±0.03 rad。默认回合长度为 15 至 21 步。全库组仍按片段均速给指令，默认回合长度为 48 至 80 步。两组均保证设定时限至少覆盖一次完整的世界模型训练窗口，回放不会跨过重置。倒地环境与两组短回合互斥。

固定旧策略第 11013 步的权重，在 1024 个环境中采集 425 步，抽取 16384 个 13 帧窗口。按机身航向统计，窗口平均前进速度超过 0.3 m/s 的比例从 0.26% 提高到 27.92%。训练日志的 `wm/forward_windows` 使用机身坐标系，包含运动初始化与探索噪声。自主行走看从站姿开始的 `probe/walk`。

用世界模型展开 32 步，通过 BPTT 和 Critic 更新策略，无 PPO。保留 Go2 足底摩擦、躯干质心、编码器、延迟和观测随机化，关闭推扰。世界模型读取物理随机化参数、上次动作及实际向上外力。策略仅使用观测历史。

## 倒地恢复课程

每 2000 控制步从默认站姿进行独立测试，站立、0.6 m/s 前进、2 m/s 前进、后退、左右横移和左右旋转各 64 个环境。要求 5 秒内无重置、躯干高于 0.18 m、竖直分量大于 0.75。后 4 秒的平均偏航角速度误差须小于 0.5 rad/s。平均水平速度误差上限为站立 0.20、普通行走 0.35、最高前进速度 0.70、原地旋转 0.30 m/s。

站立通过率达到 80%、0.6 m/s 前进达到 70%，连续两次达标后，恢复比例从 0 增至 10%。此后每连续两次达标增加 10 个百分点，最高 40%。新比例在各环境重置时生效。`--recovery-fraction 0.1` 等参数可用于单独的固定比例实验。

TO 没有 Go2 起身示范。恢复环境从随机左右侧倒或仰倒姿态启动，按模型与地面的接触深度设置高度，速度指令为零。躯干低于 0.12 m 或倾斜超过 70° 时最多允许 250 步恢复。倒地期间暂停速度追踪和 AMP 风格回报，用躯干朝上程度与高度引导翻身。连续倒地 125 步时有 80% 概率向躯干施加最多 50 步的上拉力。首次进入恢复阶段时为 80 N，之后每 12000 控制步减少 10 N，最低为零。

无辅助评估单独关闭上拉和观测噪声。只统计首次尝试，要求 5 秒内连续 0.5 秒躯干高度超过 0.22 m、竖直分量大于 0.9、竖直速率低于 0.5 m/s 且至少一脚触地。结果写入 `logs/go2_eval/<时间>/recovery.json`。
