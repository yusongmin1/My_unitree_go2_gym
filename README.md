# Go2 四足、后腿和前腿切换

mjlab 任务名为 `Mjlab-Stand-Switch-Unitree-Go2`。在同一回合中，一套 PPO 策略控制 12 个关节，可从四足站立切换为后腿或前腿支撑，再切回四足。直接在两种双足模式间切换时，参考姿态会经过四足。所有模式都以持续踏步为训练目标。任务在平地仿真中运行，尚未做实机验证。

## 运行

以下命令在项目目录执行。本机已安装到 `.venv`，通过 `--system-site-packages` 复用 Miniconda 中的 CUDA PyTorch、mjlab 和 MuJoCo 依赖。解释器为 Python 3.13.9。训练只写入本地 TensorBoard 和检查点。

```bash
cd "/home/zju/Documents/ChatGPT/New project/go2_stand"
./status.sh
tail -f logs/train.log
```

在另一个终端中可按需执行下列命令。

```bash
.venv/bin/python -m unittest -v test_task test_controls
.venv/bin/python evaluate.py
.venv/bin/python evaluate.py --video preview_proprio.mp4
.venv/bin/python play.py
.venv/bin/python -m tensorboard.main --logdir logs/rsl_rl/go2_stand_proprio --host 127.0.0.1
```

`play.py` 默认加载最近保存的模型。按终端输出打开 Viser，在 Commands → Go2 command → Support 中选 Quadruped、Rear legs 或 Front legs，拖动三个速度滑块。手动模式下按 March in place 将三个速度清零。Auto 恢复自动采样。可通过 `--checkpoint 路径` 指定模型，评估脚本同样支持这个参数。每次跌倒仍从四足复位。

首次从头训练和断点续训分别使用以下两条命令，当前已有训练时无需重复启动。

```bash
./train.sh
./train.sh --agent.resume True --agent.load-run 2026-12-21_12-03-23
```

默认使用 GPU 0、2048 个环境、每轮 24 步和 10000 轮 PPO，每 50 轮保存一次。续训时 `--agent.max-iterations` 表示追加轮数。每次训练会在 `logs/rsl_rl/go2_stand_proprio/` 下新建目录，保存 `params/`、TensorBoard 事件和 `model_*.pt`。本次启动日志为 `logs/train.log`，进程号记录在 `logs/train.pid`。旧版 58 维检查点保存在 `logs/rsl_rl/go2_stand/`。新训练、评估、回放和 Sim2Sim 使用 `go2_stand_proprio` 下的 51 维模型。显式传入旧模型会报维度不兼容。

## 指令与策略

Actor 输入 51 维，其中前 9 维为 `cmd`。下表从 0 开始编号。四条腿顺序为 FL、FR、RL、RR，各腿的关节顺序为 hip、thigh、calf。

| 索引 | 含义 |
|---|---|
| 0–2 | 目标 vx、vy（m/s）和目标偏航角速度（rad/s） |
| 3–5 | 模式独热编码，依次对应四足、后腿支撑、前腿支撑 |
| 6 | 连续过渡量，四足为 0，后腿为 +1，前腿为 −1 |
| 7–8 | 1.8 Hz 步态相位的正弦和余弦 |
| 9–11 | 机身坐标系下的 IMU 三轴陀螺仪原始读数 |
| 12–14 | 机身坐标系下的重力方向 |
| 15–26 | 12 个关节相对初始姿态的角度 |
| 27–38 | 12 个关节速度乘以 0.05 |
| 39–50 | 上一步的 12 维动作 |

Critic 共 62 维，在这 51 维之后追加 3 维实际平面速度与世界竖直轴角速度、4 维足端接触状态、4 维足底离地高度。训练奖励、仿真评估和界面可以读取这些真实量。Actor 和 Sim2Sim 策略输入均不读取这些量。实机需提供与仿真同坐标系的 IMU 读数和重力方向估计。

### 髋关节

四条腿的 hip 参考角在全部模式和切换轨迹中均为 0°。大腿和小腿的起身中间点已按新的 hip 参考角重新优化。每个 hip 的残差动作乘以 0.055 rad，动作限幅为 ±3，因此 PD 目标角最大约 ±9.45°。负载和动态响应会让实际关节角偏离目标。奖励按实际关节角的平方惩罚，超过 6° 的部分额外惩罚，保留横向平衡能力。

训练日志中的 `hip_abs_deg` 为四个 hip 实际绝对角的回合平均值，`hip_peak_deg` 记录回合内最大绝对角。评估与 Sim2Sim 则按指令选择参与踏步的腿，输出各阶段最后 1.5 秒的平均绝对角与第 95 百分位，单位为度。

### 手动指令

在已构建的 mjlab 环境中可按下列方式发送指令。每次调用后重新读取观测并运行控制循环，在下一次切换时再发送新指令。手动指令保持到下一条指令或回合复位。

```python
cmd = env.unwrapped.command_manager.get_term("cmd")
cmd.set_command(mode=1, vx=0.0, vy=0.0, wz=0.0)  # 后腿原地踏步
obs = env.get_observations()
# 运行若干控制步后，可调用 cmd.set_command(2, .15, 0., .2) 切为前腿
# 再调用 cmd.set_command(0) 返回四足
```

每个回合从四足站立、零速开始，0.5–1.4 秒后随机切换，后续每 3.2–4.8 秒改变一次模式。四足与双足之间的参考过渡用时 0.8 秒，双足互换为 1.6 秒。训练中 35% 的重采样给出零速，其余指令范围在前 48000 个控制步逐步扩展到 ±0.55 m/s、±0.30 m/s、±0.8 rad/s。频率不随速度降低。机身俯仰目标为后腿 −78° 和前腿 +78°。水平朝向由机身侧轴投影确定，以免竖起时机头投影过短。

控制频率 50 Hz，物理仿真 200 Hz。策略输出为相对预设关节轨迹的修正量。部署或换仿真器时要保留 `go2_stand/command.py` 中的参考轨迹、动作缩放和 PD 控制。初始轨迹通过 MuJoCo 前向仿真优化起身中间点。奖励包含姿态、机身高度、有效支撑、交替抬脚与着地、速度跟踪，并惩罚滑步、机身晃动、关节越限、力矩和动作突变。机身或腿部非足端触地、严重侧翻及过低高度会触发复位。

## 验收

`test_task.py` 检查模型、名义起身动力学、指令切换、零速步态目标、坐标系和采样。训练日志的 `rear_support_steps` 和 `front_support_steps` 统计每回合达到目标姿态、指定腿着地且另一对腿悬空的控制步数，乘 0.02 可换算为秒。

`evaluate.py` 默认运行 64 个仿真回合，测试 0→1→2→0 与 0→2→1→0 两个顺序，每个顺序分零速和运动两组，每组 16 次。用 `--velocity 0.2 0.0 0.3` 可改运动组的指令。只统计未发生复位的连续轨迹，各阶段取最后 1.5 秒。survived 为累计未跌倒数，support 为满足姿态与支撑要求的帧占比，gait_match 为相位与脚接触或抬脚状态的符合度。marching 要求支撑达标帧至少 90%，且每条参与踏步的腿都至少两次抬高超过 2 cm 并落地。xy_rmse、yaw_rmse 分别是幸存回合的平面速度和偏航角速度均方根误差。训练早期可能没有回合通过全部切换。

## 环境重建

本机安装方式如下。若迁移到未安装依赖的机器，可在带兼容 CUDA PyTorch 的独立虚拟环境内使用 `python -m pip install -e .` 安装依赖。项目通过 `mjlab.tasks` 入口自动注册。所用 Go2 模型及网格来自本机 `~/Downloads/uw_rl_mjlab-main/src/assets/robots/unitree_go2/xmls/`，已复制至项目内。

```bash
/home/zju/miniconda3/bin/python -m venv --system-site-packages .venv
.venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e .
```

## 视频

评估时加上 `--video preview_proprio.mp4` 可录制第一个零速回合。前 2 秒为四足，2–6 秒为后腿支撑指令，6–10 秒为前腿支撑指令，10–14 秒切回四足。若回合提前终止，视频也会停止。视频展示一个样本，批量指标请查看评估输出。

旧版 `preview.mp4` 是 58 维策略的历史样本。新版的演示视频使用 `preview_proprio.mp4` 文件名。

## 原生 MuJoCo Sim2Sim 与手柄

```bash
cd "/home/zju/Documents/ChatGPT/New project/go2_stand"
./sim2sim.sh
```

启动时从最近训练目录选择轮次最高的检查点。窗口标题显示本次加载的模型，训练后续保存的模型需要重新启动脚本才会加载。使用 CPU 执行 RSL-RL Actor 和原生 MuJoCo 的 `mj_step`，无需 CUDA。场景配置、参考轨迹和步态时钟复用本项目的 mjlab 代码。仿真频率 200 Hz，控制频率 50 Hz。启动和跌倒复位均从四足开始，选定的模式会一直保持，直到切换或复位。窗口显示目标模式、过渡量、速度指令和实测速度。

| 操作 | 手柄（标准布局） | 键盘 |
|---|---|---|
| 前进 / 后退 | 左摇杆上 / 下 | W / S |
| 左移 / 右移 | 左摇杆左 / 右 | A / D |
| 左转 / 右转 | 右摇杆左 / 右 | Q / E |
| 四足 | 下方 A / × | 0 |
| 后腿支撑 | 上方 Y / △ | 1 |
| 前腿支撑 | 左侧 X / □ | 2 |
| 速度清零，保持当前模式踏步 | 右侧 B / ○ | 空格 |
| 复位到初始四足姿态 | Start | R |
| 退出 | 关闭窗口 | Esc |

表中按键方向指右侧四颗面键的位置。摇杆回中时速度指令立即归零。按下清零键、复位、手柄断开或更换设备之后，先松开方向键并让摇杆回中，再重新推动。默认死区 12%，满量程前后 ±0.55 m/s、横向 ±0.30 m/s、转向 ±0.80 rad/s。速度上升有约 0.2 秒的斜坡。鼠标左键拖动转动视角，滚轮缩放。

```bash
# 降到半速，指定 GLFW 手柄编号
./sim2sim.sh --gain 0.5 --pad 0
# 连续打印轴值和标准按键编号，Ctrl+C 退出
./sim2sim.sh --check-pad
# 固定某个训练模型
./sim2sim.sh --checkpoint logs/rsl_rl/go2_stand_proprio/2026-12-21_12-03-23/model_300.pt
# 无窗口复测零速和运动时两种方向的连续切换
./sim2sim.sh --headless
# 仅测试渲染和手柄连接，20 帧后退出
./sim2sim.sh --window-test
```

`--check-pad` 显示的前四个轴为左 X、左 Y、右 X、右 Y，标准按钮编号 0、1、2、3、7 分别为 A、B、X、Y、Start。没有可识别手柄时可用键盘。非标准布局可传入 `--mapping /path/to/gamecontrollerdb.txt` 加载 GLFW 兼容映射。此脚本只控制仿真，不连接真实机器人。

## TODO

- [ ] 随机化信息与obs噪声
- [ ] 转子惯量
- [ ] 离地的双脚未进行约束
- [ ] 基座一晃一晃的
- [ ] 推扰
- [ ] 粗糙与斜坡地形