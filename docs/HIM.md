# Go2 多姿态站立 HIM 版本

任务 `Mjlab-Stand-Switch-HIM-Unitree-Go2`，实验名 `go2_stand_him`。在原站立任务上加入 [HIMLoco](https://arxiv.org/abs/2312.11460) 的混合内部模型，只移植 rsl_rl 部分，代码在 `go2_stand/him.py`。环境、奖励、指令采样、电机和随机化与普通版本相同。

## 使用

```bash
scripts/train.sh --him --env.scene.num-envs 4096 --agent.max-iterations 20000
scripts/train.sh --him --resume        # 续训最新模型
.venv/bin/python scripts/play.py --him   # Viser 回放，导出 ONNX
scripts/sim2sim.sh --him               # 原生 MuJoCo Sim2Sim，手柄或键盘控制
```

均默认加载 `logs/rsl_rl/go2_stand_him` 下最新的模型，用 `--checkpoint 路径` 指定。加载时会检查模型类型，HIM 模型不加 `--him` 或普通模型加了 `--him` 都会报错。

## 速度跟踪 RMSE 热力图

`scripts/eval_velocity_grid.py` 加 `--him` 即可测 HIM 模型。默认结果写入 `logs/velocity_grid_him/`，不覆盖普通版本的 `logs/velocity_grid/`。其余参数、文件命名和统计方式与 [README](../README.md#速度跟踪-rmse-热力图) 相同。

```bash
# mjlab GPU 并行，三种步态共 6 张热力图，约 10 秒
.venv/bin/python scripts/eval_velocity_grid.py --him

# 固定检查点
.venv/bin/python scripts/eval_velocity_grid.py --him \
  --checkpoint logs/rsl_rl/go2_stand_him/2026-12-23_20-16-03/model_19999.pt

# 按参考图范围测试，单独保存
.venv/bin/python scripts/eval_velocity_grid.py --him --reference-range --out logs/velocity_grid_him_reference

# CPU 原生 MuJoCo 逐格测试，每格开始时用第一帧填满 6 帧历史
.venv/bin/python scripts/eval_velocity_grid.py --him --device cpu --gaits quad --step 0.2 --out logs/grid_cpu_him
```

`model_19999.pt` 的 GPU 默认网格结果如下，所有格点均未跌倒。四足范围为 vx ±1.0 m/s、yaw ±1.0 rad/s，前腿和后腿支撑为 vx ±0.55 m/s、yaw ±0.8 rad/s，步长 0.05。

| 文件前缀 | 有效格 | vx RMSE 均值 / 最大（m/s） | yaw RMSE 均值 / 最大（rad/s） |
| --- | ---: | ---: | ---: |
| `gait0_quad` | 1681/1681 | 0.038 / 0.138 | 0.066 / 0.145 |
| `gait1_hand` | 759/759 | 0.043 / 0.101 | 0.071 / 0.163 |
| `gait2_leg` | 759/759 | 0.049 / 0.087 | 0.081 / 0.152 |

四足 vx 误差在 |vx| 接近 1.0 m/s 时最大。

## 网络

| 部分 | 输入 | 结构 | 输出 |
| --- | --- | --- | --- |
| 估计器编码器 | 6 帧 × 51 维 = 306，旧帧在前 | 128、64 | 3 维速度估计和 16 维单位潜变量 |
| 估计器目标网络 | 下一帧 51 维 | 128、64 | 16 维潜变量，只用于训练 |
| Actor | 当前帧 51、速度估计 3、潜变量 16，共 70 | 256、256、128 | 12 维关节残差 |
| Critic | 与普通版本相同的 62 维特权观测 | 256、256、128 | 价值 |

每帧 51 维与普通版本的 Actor 观测相同：指令 9、陀螺仪 3、重力投影 3、关节位置 12、关节速度乘 0.05 后 12、上一步动作 12。速度估计的监督量为水平航向系 vx、vy 和世界竖直速度。

估计器用独立的 Adam 训练，学习率 1e-3，梯度裁剪 10。损失为速度均方误差加 32 个原型的交换对比损失（Sinkhorn ε=0.05，3 次迭代，温度 3）。PPO 梯度不经过估计器。每轮先更新 PPO，再更新估计器，顺序反过来会让 KL 偏大，自适应学习率被压到下限。

复位时历史用复位后第一帧填满。ONNX 和 Sim2Sim 都按这个约定维护历史，ONNX 输入为展平后的 306 维。

## 电机和惯量

Go2 关节转子惯量取 J = 1.11842e-4 kg·m²，按反射惯量 J·N² 设置关节 armature，替换 XML 中默认的 0.01。PD 增益按 10 Hz 自然频率、阻尼比 2 计算：Kp = armature·ω²，Kd = 4·armature·ω，ω = 2π·10 rad/s。

| 关节 | 减速比 N | armature (kg·m²) | Kp (N·m/rad) | Kd (N·m·s/rad) | 力矩上限 (N·m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| hip、thigh | 6.33 | 0.004481 | 17.692 | 1.1263 | 23.7 |
| calf | 12.1536（6.33 × 1.92） | 0.016520 | 65.219 | 4.1520 | 35.5 |

关节阻尼 0.1、摩擦损耗 0.2 沿用 XML。训练用 mjlab 内置位置执行器，Sim2Sim 在原生 MuJoCo 中添加同参数的位置执行器，并把同样的 armature 写入关节。常量定义在 `go2_stand/motion.py`。

## 随机化

| 时机 | 内容 |
| --- | --- |
| 环境初始化 | 每个关节 Kp、Kd 各乘 0.9–1.1 的对数均匀倍率 |
| 环境初始化 | 每个电机扭矩倍率 0.9–1.1，作用于限幅后的输出，力矩上限同步缩放 |
| 环境初始化 | 机身质量 ±1 kg，hip、thigh、calf 连杆质量各乘 0.9–1.1 |
| 环境初始化 | 四足共享摩擦系数 0.3–1.2 |
| 环境初始化 | 关节编码器偏置 ±0.01 rad |
| 环境初始化 | 机身质心 x、y、z 各偏移 ±0.025 m |
| 每次复位 | 关节在四足站姿上加 ±0.1 rad 扰动，速度为零 |
| 每隔 4–6 s | 推扰线速度 x、y、z 为 ±0.5、±0.5、±0.2 m/s，角速度 roll、pitch、yaw 为 ±0.52、±0.52、±0.78 rad/s |
| 每个物理步 | 位置目标延迟 0–3 个物理步，即 0–15 ms，每步重新抽取 |

Actor 观测加均匀噪声：陀螺仪 ±0.2 rad/s，重力投影 ±0.05，关节位置 ±0.01 rad，关节速度 ±0.5 rad/s（在乘 0.05 之前）。噪声加在每帧上，历史中各帧噪声独立。速度监督量和 Critic 不加噪声。

play、评估和 Sim2Sim 关闭全部随机化、延迟和噪声。

## 结果

4096 个环境训练 20000 轮，用时约 2 小时 57 分钟，模型为 `logs/rsl_rl/go2_stand_him/2026-12-23_20-16-03/model_19999.pt`。最后 50 轮平均：线速度跟踪奖励 1.83，偏航跟踪奖励 1.26，平面速度误差 0.171 m/s，偏航误差 0.152 rad/s，回合长度 982 步（满长 1000）。

原生 MuJoCo Sim2Sim 中按顺序执行下列指令，每段去掉前 1.5 s 后取平均绝对误差，全程未摔倒。

| 模式 | 指令 vx、vy、wz | vx 误差 | vy 误差 | wz 误差 |
| --- | --- | ---: | ---: | ---: |
| 四足 | 0.8、0、0 | 0.019 | 0.024 | 0.065 |
| 四足 | 0、0.6、0 | 0.043 | 0.243 | 0.060 |
| 四足 | 0.5、0、0.8 | 0.027 | 0.032 | 0.060 |
| 四足 | 0、0、0 | 0.001 | 0.000 | 0.002 |
| 后腿站立 | 0.4、0、0 | 0.046 | 0.110 | 0.063 |
| 后腿站立 | 0、0、0.6 | 0.016 | 0.115 | 0.051 |
| 前腿站立 | 0.4、0、0 | 0.022 | 0.116 | 0.041 |

四足侧移 0.6 m/s 时实际只走到约 0.36 m/s。双足站立时 vy 误差约 0.11 m/s，来自身体左右晃动。未做实机部署。
