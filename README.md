<div align="center">
  <h1 align="center">Unitree GO2 GYM --于松民</h1>
  <p align="center">
 
  </p>
</div>
 
<p align="center">
  🎮🚪 <strong>这是一个基于 Unitree 机器人实现强化学习的示例仓库开源后修改而成的仓库，支持 Unitree Go2。</strong> 🚪🎮
</p>
 
<p align="center">
  本仓库融合了多种强化学习算法（标准 PPO、DreamwaQ、AMP、CTS、PIE），在一个统一框架内支持 12 种训练任务。
</p>
 
---
 
## 📌 算法与任务总览
 
本仓库在 `legged_gym/envs/` 下按算法分组组织任务，在 `rsl_rl/` 下保留了全部算法栈。通过 `task_registry` 的动态 runner 调度，每个任务自动选择对应的算法、网络和 runner。
 
| 算法 | task 名 | 环境目录 | 算法类 / Runner |
|---|---|---|---|
| **标准 PPO** | `go2_trot` | `Go2_MoB/Go2_Trot/` | `PPO` / `OnPolicyRunner` |
| **标准 PPO** | `go2_jump` | `Go2_MoB/Go2_Jump/` | `PPO` / `OnPolicyRunner` |
| **DreamwaQ** | `go2_stand` | `Go2_Stand/` | `PPO_DreamWaQ` / `DreamWaQRunner` |
| **DreamwaQ** | `go2_dreamwaq` | `Go2_DreamWaQ/` | `PPO_DreamWaQ` / `DreamWaQRunner` |
| **DreamwaQ** | `a2_dreamwaq` | `A2_DreamWaQ/` | `PPO_DreamWaQ` / `DreamWaQRunner` |
| **PIE（DreamwaQ 栈）** | `go2_pie` | `Go2_PIE/` | `PPO_DreamWaQ` / `DreamWaQRunner` |
| **AMP + DreamwaQ** | `go2_amp_dreamwaq` | `Go2_AMP_DreamWaQ/` | `PPO_DreamWaQ_AMP` / `DreamWaQRunner_AMP` |
| **CTS** | `go2_cts` | `Go2_Cts/` | `CTS` / `OnPolicyRunnerCTS` |
| **CTS** | `a2_cts` | `A2_Cts/` | `CTS` / `OnPolicyRunnerCTS` |
| **AMP + CTS** | `go2_amp_cts` | `Go2_AMP_Cts/` | `AMPCTS` / `OnPolicyRunnerCTSAMP` |
 
### 算法简介
- **标准 PPO**：ETH legged_gym 原版 PPO，用于各类特技动作（trot/jump/backflip 等）。
- **DreamwaQ**：基于隐式地形想象（CENet/VAE）的鲁棒四足运动，从历史观测编码出隐式地形 latent + 显式线速度估计。参考论文 [Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning](https://arxiv.org/abs/2301.10602)。`go2_stand` 也使用该算法栈。
- **AMP（Adversarial Motion Priors）**：用判别器引导策略学习参考动作（mocap 数据），让运动风格更自然。参考 [rl_amp](https://github.com/fan-ziqi/rl_amp)。
- **CTS（Concurrent Teacher-Student）**：师生并行训练 + 隐变量蒸馏，teacher 吃 privileged obs，student 吃 history obs。参考论文 [arxiv 2405.10830](https://arxiv.org/abs/2405.10830)。
- **PIE（Parkour with Interval Exercises，跑酷任务）**：基于 DreamwaQ 算法栈的跑酷地形任务。地形为跑酷 7 类（断崖 gap / 石阵 / 双排石 / 单排石 / 独木桥 / 跨栏 / 半坡，共 0.65；半坡最高约 33°）+ 纵向上下楼梯（台阶宽 0.25m / 0.30m 各 0.10）+ 纯粗糙地（0.15），复用 `terrain.py` 的 curriculum 难度分级。
 
---
 
## 🔁 流程说明
 
强化学习实现运动控制的基本流程为：
 
`Train` → `Play` → `Sim2Sim` → `Sim2Real`
 
- **Train**: 通过 Gym 仿真环境，让机器人与环境互动，找到最满足奖励设计的策略。通常不推荐实时查看效果，以免降低训练效率。
- **Play**: 通过 Play 命令查看训练后的策略效果，确保策略符合预期。
- **Sim2Sim**: 将 Gym 训练完成的策略部署到其他仿真器，避免策略小众于 Gym 特性。
- **Sim2Real**: 将策略部署到实物机器人，实现运动控制。
 
## 🛠️ 使用指南
### 0. 安装依赖
python环境：3.8
#### Isaacgym 安装
 
```bash
pip install -e ~/isaacgym/python
```
#### rsl_rl 算法库（含 PPO / DreamwaQ / AMP / CTS 全部算法）
```bash
pip install -e ./rsl_rl
```
#### legged_gym
```bash
pip install -e .
```
#### AMP 额外依赖（仅 AMP 系列任务需要）
```bash
pip install pybullet   # AMP 动作数据加载（pybullet_utils.transformations）
```
 
### 1. 训练
 
运行以下命令进行训练（所有命令需在仓库根目录下执行，AMP 任务依赖 `datasets/` 相对路径）：
 
#### 标准 PPO 任务
```bash
python legged_gym/scripts/train.py --task=go2_trot --headless
```

```bash
python legged_gym/scripts/train.py --task=go2_jump --headless
```
 
#### DreamwaQ 任务
```bash
python legged_gym/scripts/train.py --task=go2_stand --headless
```

```bash
python legged_gym/scripts/train.py --task=go2_dreamwaq --headless
```

```bash
# 宇树 A2（资产来自 unitree_ros/a2_description）
python legged_gym/scripts/train.py --task=a2_dreamwaq --headless
```
 
#### PIE 任务（跑酷地形，DreamwaQ 栈）
```bash
python legged_gym/scripts/train.py --task=go2_pie --headless
```
 
#### AMP + DreamwaQ 任务
```bash
python legged_gym/scripts/train.py --task=go2_amp_dreamwaq --headless
```
 
#### CTS 任务
```bash
python legged_gym/scripts/train.py --task=go2_cts --headless
```

```bash
python legged_gym/scripts/train.py --task=a2_cts --headless
```
 
#### AMP + CTS 任务
```bash
python legged_gym/scripts/train.py --task=go2_amp_cts --headless
```
 
 
#### ⚙️  参数说明
- `--task`: 必选参数，可选值见上方任务总览表
- `--headless`: 默认启动图形界面，设为 true 时不渲染图形界面（效率更高）
- `--resume`: 从日志中选择 checkpoint 继续训练
- `--experiment_name`: 运行/加载的 experiment 名称
- `--run_name`: 运行/加载的 run 名称
- `--load_run`: 加载运行的名称，默认加载最后一次运行
- `--checkpoint`: checkpoint 编号，默认加载最新一次文件
- `--num_envs`: 并行训练的环境个数
- `--seed`: 随机种子
- `--max_iterations`: 训练的最大迭代次数
- `--sim_device`: 仿真计算设备，指定 CPU 为 `--sim_device=cpu`
- `--rl_device`: 强化学习计算设备，指定 CPU 为 `--rl_device=cpu`
 
**默认保存训练结果**：`logs/<experiment_name>/<date_time>_<run_name>/model_<iteration>.pt`
 
> 各算法的训练日志已按算法分类存放在 `logs/` 下的子目录（`dreamwaq/`、`amp_dreamwaq/`、`amp_cts/`），便于回溯。
 
---
 
### 2. Play
 
不同算法使用对应的 play 脚本（因为各算法的推理/导出逻辑不同）：
 
#### 标准 PPO 任务
```bash
python legged_gym/scripts/play.py --task=go2_trot
```

```bash
python legged_gym/scripts/play.py --task=go2_jump
```
 
#### DreamwaQ / AMP + DreamwaQ 任务
```bash
python legged_gym/scripts/play_dreamwaq.py --task=go2_stand
```

```bash
python legged_gym/scripts/play_dreamwaq.py --task=go2_dreamwaq
```

```bash
python legged_gym/scripts/play_dreamwaq.py --task=a2_dreamwaq
```

```bash
python legged_gym/scripts/play_dreamwaq.py --task=go2_amp_dreamwaq
```
 
#### PIE 任务（DreamwaQ 栈）
```bash
python legged_gym/scripts/play_dreamwaq.py --task=go2_pie
```
 
#### CTS 任务
```bash
python legged_gym/scripts/play_cts.py --task=go2_cts
```

```bash
python legged_gym/scripts/play_cts.py --task=a2_cts
```
 
#### AMP + CTS 任务
```bash
python legged_gym/scripts/play_amp_cts.py --task=go2_amp_cts
```
```bash
python legged_gym/scripts/play_amp_cts.py --task=go2_amp_cts_run
```
#### AMP 动作数据回放（查看 mocap 参考动作，isaacgym 版）
```bash
python legged_gym/scripts/replay_amp_data.py --task=go2_amp_cts
```

#### AMP 动作数据回放（MuJoCo 版，不依赖 isaacgym）
```bash
python deploy_mujoco/replay_amp_mujoco.py
```
```bash
python deploy_mujoco/replay_amp_mujoco.py --motion datasets/mocap_motions_go2/forward.txt
```
```bash
python deploy_mujoco/replay_amp_mujoco.py --speed 0.3
```
```bash
# 可选：实时显示四个 hip 关节角度曲线（默认关闭）
python deploy_mujoco/replay_amp_mujoco.py  --motion datasets/mocap_motions_go2/forward_hip_sym.txt --plot-hips --speed 0.3
```
 
**说明**：
 
- Play 启动参数与 Train 相同。
- 默认加载实验文件夹上次运行的最后一个模型。
- 可通过 `load_run` 和 `checkpoint` 指定其他模型。
- `replay_amp_mujoco.py` 默认只回放；加 `--plot-hips` 会弹出 FL/FR/RL/RR hip 角度滚动曲线窗口。
 
#### 💾 导出网络
 
Play 会导出 Actor 网络，保存于 `logs/{experiment_name}/exported/policies` 中：
- 普通网络（MLP）导出为 `policy_1.pt`
- DreamwaQ 网络通过 `export_policy_as_dwaq` 导出为 `policy_dwaq.pt`（含 VAE/CENet）
- CTS 网络通过 `export_policy_as_cts` 导出为 `policy_cts.pt`（含 student encoder）

---

### 3. Sim2Sim（MuJoCo 部署验证）

将训练好的策略部署到 MuJoCo 仿真器验证效果。不同算法使用对应的 sim2sim 脚本（位于 `deploy_mujoco/`）：

#### 标准 PPO 任务
```bash
python deploy_mujoco/sim2sim_go2_trot.py
```

```bash
python deploy_mujoco/sim2sim_go2_jump.py
```

#### DreamwaQ 任务（加载 policy_dwaq.pt）
```bash
python deploy_mujoco/sim2sim_go2_stand.py
```
键盘 / 手柄：`A` 四足 / `B` handstand / `Y` legstand（十字键 上/左/右 亦可）；速度上限随模式切换。加 `--plot-height` 可实时绘制基座高度。

```bash
python deploy_mujoco/sim2sim_go2_dreamwaq.py
```

```bash
# 宇树 A2；默认平地，加 --terrain 用楼梯场景
python deploy_mujoco/sim2sim_a2_dreamwaq.py
python deploy_mujoco/sim2sim_a2_dreamwaq.py --terrain
```

#### AMP + DreamwaQ 任务（加载 policy_dwaq.pt）
```bash
python deploy_mujoco/sim2sim_go2_amp_dreamwaq.py
```

#### CTS 任务（加载 policy_cts.pt）
```bash
python deploy_mujoco/sim2sim_go2_cts.py
```

```bash
python deploy_mujoco/sim2sim_a2_cts.py
python deploy_mujoco/sim2sim_a2_cts.py --terrain
```

#### AMP + CTS 任务（加载 policy_cts.pt）
```bash
python deploy_mujoco/sim2sim_go2_amp_cts.py
```

#### PIE 任务（深度相机 + GRU；默认自动加载最新 checkpoint）
```bash
# 自动找 logs/go2_pie 下最新 model_*.pt
python deploy_mujoco/sim2sim_go2_pie.py

# 也可手动指定
python deploy_mujoco/sim2sim_go2_pie.py --load_model logs/go2_pie/<run>/model_xxx.pt
```
深度输入对齐训练：MuJoCo `pie_head_depth` 渲染 **48×27**，四边裁 2 → **2×23×44**。加 `--terrain` 用地形场景。

**说明**：
- 各脚本默认从 `logs/<experiment_name>/exported/policies/` 加载导出的策略（需先运行对应 Play 脚本导出）。
- 可通过 `--load_model` 参数指定其他策略文件路径。
- PIE 网络改版后旧 checkpoint 不兼容，需用新架构重训的模型。
 
---
 
## 📂 仓库结构
 
```
.
├── legged_gym/
│   ├── envs/
│   │   ├── base/                 # 基类（BaseTask / LeggedRobotCfg 等）
│   │   ├── Go2_MoB/              # 标准 PPO: trot / stairs / jump
│   │   ├── Go2_Stand/            # DreamwaQ: go2_stand（倒立/直立/四足）
│   │   ├── Go2_DreamWaQ/         # DreamwaQ 任务（Go2）
│   │   ├── A2_DreamWaQ/          # DreamwaQ 任务（Unitree A2）
│   │   ├── Go2_PIE/              # PIE 跑酷任务（DreamwaQ 栈 + 跑酷地形）
│   │   ├── Go2_AMP_DreamWaQ/     # AMP + DreamwaQ 任务
│   │   ├── Go2_Cts/              # CTS 任务（Go2）
│   │   ├── A2_Cts/               # CTS 任务（Unitree A2）
│   │   ├── Go2_AMP_Cts/          # AMP + CTS 任务
│   │   └── __init__.py           # 注册全部 task
│   ├── scripts/                  # train.py + 各算法的 play 脚本
│   └── utils/                    # task_registry（动态 runner 调度）/ helpers / terrain / rl_gym_cmd
├── rsl_rl/                       # 算法库（PPO / DreamwaQ / AMP / CTS 全部共存）
│   └── rsl_rl/
│       ├── algorithms/           # PPO, PPO_DreamWaQ, PPO_DreamWaQ_AMP, CTS, AMPCTS, AMPDiscriminator
│       ├── modules/              # ActorCritic, ActorCriticDreamWaQ, ActorCriticCTS, VAE
│       ├── runners/              # OnPolicyRunner, DreamWaQRunner, OnPolicyRunnerCTS 等
│       ├── storage/              # RolloutStorage, RolloutStorageDreamWaQ, RolloutStorageCTS, ReplayBuffer
│       └── datasets/             # AMPLoader（AMP 动作数据加载）
├── resources/robots/             # go2 / a2（a2 来自 unitree_ros a2_description）
├── datasets/                     # AMP 动作捕捉数据（mocap_motions_go2 / mocap_motions_a1）
├── deploy_mujoco/                # Sim2Sim 部署脚本（标准 PPO / DreamwaQ / CTS / AMP）+ 手柄/箭头工具
├── resources/                    # 机器人资产（urdf / mjcf / mesh）
└── logs/                         # 训练日志（按算法分类）
```
 
---
 
# TODO List
- [X] 1.  jump任务原地转圈不行，参考go2_trot的修改command即可解决此问题  2026/8/16
- [ ] 2.  jump和trot 原地转圈会偏离原始位置，原地站立由于相位的原因会抖动
- [ ] 3.  trot 的原地转圈在isaacgym中看到基座有点晃动，需要修改
- [ ] 4.  stand 任务关节抖动，静止时后退，没有下落控制，粗糙地面没有加入训练,角速度追踪不好 ,准备把倒立，直立，平地放到一个模型中去训练，直接粗糙地形，加相位
- [ ] 5.  跳远 以及空翻任务要修改粗糙地面上，使用amp任务，在行走的状态下可以切换
- [x] 6.  dreamwaq原理写的有问题，需要修改 2026/9/6 已修改好dreamwaq任务的原理
- [x] 7.  爬楼梯任务走停住会翻车 dreamwaq任务，不会立即刹停，修改网络后会立刻刹停，cts任务本就可以立即刹停 2026/9/6
- [ ] 8.  步态规范程度不如dreamwaq 还有吴金泽那篇
- [ ] 9.  后退拖地，步态奖励没有生效
- [ ] 10. amp数据集质量不高,前进的数据集质量较差，行走时基座晃动amp任务数据质量的问题
- [x] 11. 站歪,critic删除随机化信息
- [ ] 12. 原地转圈拖地，amp比不加amp效果好，但还不是正确的思路
- [x] 13. 速度采样有死区，在amp任务中存在某些关节角度下发command不动的现象 2026/8/22 ,reset_dof_pos 0.5到1.5,尽量覆盖全部空间，此外对于amp任务，要等待至机器人可以完整上楼梯，否则会卡住导致command死区
- [x] 14. 四条腿抬脚高度和抬脚时间不一致，推测是feet_air_time奖励的影响，去掉feet_air_time奖励，发现四条腿抬脚高度趋于一致，amp_cts任务提供的是加上的，其他任务没有加，可以进行对比2026/8/24
- [x] 15. 下楼梯会滑下去，滑下去也会失控
- [x] 16. 下楼梯后腿绊在楼梯上导致翻倒,dreamwaq任务,这是奖励的问题,小狗腿部太短，正常下楼梯会有腿部和楼梯的碰撞，碰撞奖励删除就不会出现此问题,
- [ ] 17. 下楼梯虽然不会摔倒，但是没有采用对角步态，稳定没有对角步态高
- [ ] 18. 走歪
- [x] 19. 后退不走直线
- [x] 20. 横着走特别慢 amp任务 2026/9/14 修改amp obs解决此问题
- [ ] 21. 横着走会摔倒，dreamwaq任务已经不会摔倒了
- [x] 22. 一个楼梯没上去，后腿会发疯,添加转子惯量后此现象消失
- [ ] 23. 速度过低时机器人在楼梯上被卡住,0.5m/s及以下，下楼梯较为明显
- [ ] 24. 第一次上楼梯有一个比较严重的磕碰，部分模型解决
- [ ] 25. 倒着下楼梯后会磕碰到地面
- [ ] 26. 高速度高角速度失稳
- [ ] 27. amp 3m/s的速度在不平坦地形上奔跑
- [ ] 28. 自身负载还不够大
- [x] 29. 平地发疯，在仿真中就能看出来
- [x] 30. 后退不会回到正确的位置
- [x] 31. 爬楼梯后腿使用大腿跨越楼梯，这是不正确的思路,stumble奖励系数过大
- [x] 32. go2温度高了之后性能下降，torque_multiplier_range 改为 0.8 1.2 会明显感受到原来的性能下降现象减少
- [ ] 33. 机器人行走有时候基座有横滚不平，pitch角度不平
- [ ] 34. 高速运动时基座高度降低,
- [ ] 35. 上楼梯的时候基座偏低,容易磕碰到腿部
- [ ] 36. 鲁棒性不如moe cts开源框架
- [ ] 37. parkour 训练不出来(PIE)
- [ ] 38. 不添加惯量就发疯，moe-cts不添加惯量也没事
- [x] 39. 删除碰撞之后左脚踩右脚
- [ ] 40. 对称性奖励，不是硬限制，改为数据扩充
- [ ] 41. 上楼梯略微不走直线
- [ ] 42. 倒地恢复融合进来
# 参考文章
https://arxiv.org/pdf/2205.02824
 
https://arxiv.org/pdf/2309.05665
 
https://arxiv.org/abs/2212.03238
 
https://arxiv.org/abs/2409.15755
 
https://arxiv.org/abs/2401.16337
 
https://arxiv.org/abs/2301.10602
 
https://arxiv.org/abs/2312.11460
 
---
# 致谢

https://github.com/lupinjia/LeggedGym-Ex

https://github.com/wty-yy/go2_rl_lab

https://github.com/vassil-atn/Curriculum-Quadruped-Jumping-DRL

https://github.com/Manaro-Alpha/DreamWaQ

https://github.com/InternRobotics/HIMLoco

## 📄 许可证 (License)

本项目采用 [MIT License](./LICENSE) 开源。

本项目基于以下开源项目构建（引用其 BSD-3-Clause 许可）：

- **legged_gym / rsl_rl** — Copyright (c) 2021 ETH Zurich, Nikita Rudin — [GitHub](https://github.com/leggedrobotics/legged_gym)
- **unitree_rl_gym** — Copyright (c) 2023 Unitree Robotics — [GitHub](https://github.com/unitreerobotics/unitree_rl_gym)

**作者联系方式**：

- 于松民 (Yu Songmin)
- Email: [1902219511@qq.com](mailto:1902219511@qq.com)

### 地形感知速度命令

`Go2_DreamWaQ` / `A2_DreamWaQ` / `Go2_AMP_DreamWaQ` / `Go2_Cts` / `A2_Cts` / `Go2_AMP_Cts` 共用 [`legged_gym/utils/rl_gym_cmd.py`](legged_gym/utils/rl_gym_cmd.py)。地形比例、heading、楼梯速度课程等说明见 **[README_CMD.md](README_CMD.md)**。
