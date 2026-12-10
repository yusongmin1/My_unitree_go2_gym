# 地形感知速度命令（`rl_gym_cmd`）

本仓库将 Isaac Lab 侧的 `rl_gym_cmd` 采样约定移植为 legged_gym 共享库：

- 实现：[`legged_gym/utils/rl_gym_cmd.py`](legged_gym/utils/rl_gym_cmd.py)
- 接入任务：`Go2_DreamWaQ`、`A2_DreamWaQ`、`Go2_AMP_DreamWaQ`、`Go2_Cts`、`A2_Cts`、`Go2_AMP_Cts`

各任务通过 `attach_command_manager(env)` 调用同一套重采样与 heading 逻辑，避免多处复制粘贴。

## 设计目标

1. **楼梯开 heading，其他地形不开**  
   仅当机器人**当前脚下**是 `stairs_up` / `stairs_down` 时采样目标航向，每步用航向误差生成 yaw；离开楼梯后自动关掉 heading，改回直接 yaw。
2. **按当前所处地形限速采样（位置查表）**  
   用机器人世界坐标 `(x, y)` 查 `Terrain.terrain_type[row, col]`，再与全局课程取交集；走出本格踩到邻格时，速度上限与 heading 会跟着变。
3. **极速 / 原地转圈 / 原地站立**  
   - 极速：`limit_vel_prob` 把命令推到当前区间边界（平地允许更大 `|vx|`）  
   - 原地站立：`stand_prob` 全零命令  
   - 原地转圈：`spin_prob` 线速度归零、保留 yaw  
4. **斜坡最高约 30°，平地占比 0.05**  
   `terrain.py` 中 `slope = difficulty * tan(30°)`；六类地形比例见下表。
5. **楼梯最大速度随训练提高**  
   `stairs_vel_curriculum` 按 iteration 抬高楼梯 `|vx|` 上限。

## 地形比例（六类）

顺序与 `Terrain.make_terrain` 一致：

| 索引 | 名称 | 比例 |
| --- | --- | --- |
| 0 | 光滑斜坡 `smooth_slope` | 0.15 |
| 1 | 粗糙斜坡 `rough_slope` | 0.15 |
| 2 | 下楼梯 `stairs_down` | 0.25 |
| 3 | 上楼梯 `stairs_up` | 0.30 |
| 4 | 障碍 `obstacles` | 0.10 |
| 5 | 平地 `flat` | 0.05 |

配置示例：

```python
terrain_proportions = [0.15, 0.15, 0.25, 0.30, 0.10, 0.05]
terrain_names = ("smooth_slope", "rough_slope", "stairs_down", "stairs_up", "obstacles", "flat")
```

> `Go2_PIE` 仍使用更长的跑酷比例表；`make_terrain` 仅在 **恰好 6 类** 时把第 6 类当作平地，不会改动 PIE 的 parkour 索引。

## 各地形速度上限

与全局课程取交集后得到实际采样区间：

| 地形 | `lin_vel_x` | `lin_vel_y` | `ang_vel_yaw` |
| --- | --- | --- | --- |
| flat | `(-4.0, 4.0)` | `(-1.0, 1.0)` | `(-3.0, 3.0)` |
| smooth_slope | `(-1.5, 1.5)` | `(-1.0, 1.0)` | `(-1.5, 1.5)` |
| rough_slope | `(-1.5, 1.5)` | `(-1.0, 1.0)` | `(-1.5, 1.5)` |
| stairs_up / stairs_down | 课程起步 `±1.0`，经 1.2 / 1.4 到 `±1.5` | `(-1.0, 1.0)` | `(-1.5, 1.5)` |
| obstacles | `(-1.0, 1.0)` | `(-1.0, 1.0)` | `(-1.5, 1.5)` |

楼梯 `vx` 上限课程（默认，对称区间 `[-max, max]`）：

| iter | 楼梯 max vx |
| --- | --- |
| 0 | 1.0 |
| 10000 | 1.2 |
| 15000 | 1.4 |
| 25000 | 1.5 |

全局范围课程（再被上表截断）：

| iter | 全局 `vx` | `vy` | `yaw` |
| --- | --- | --- | --- |
| 0 | `±1.0` | `±1.0` | `±1.0` |
| 10000 | `±2.0` | `±1.0` | `±2.0` |
| 20000 | `±3.0` | `±1.0` | `±2.5` |
| 35000 | `±4.0` | `±1.0` | `±3.0` |

## 边界极速组合课程（`limit_vel_curriculum`）

`limit_vel_prob` 概率不变；变的是允许抽哪些方向码（`-1/0/+1` → 当前范围下界 / 0 / 上界）。

| iter | 组合 | 数量 | 说明 |
| --- | --- | --- | --- |
| 0 | `vx∈{±1} × vy∈{±1} × yaw∈{±1,0}` | 12 | 含斜向极速 |
| 25000 | 见下表 | 12 | 去掉斜向，保留前进×转向 6 种 + **横向×转向 6 种** |

25000 起显式组合：

| 类型 | `(vx, vy, yaw)` 码 | 种数 |
| --- | --- | --- |
| 前进极速 × 转向（无横向） | `(±1, 0, -1/0/+1)` | 6 |
| 横向极速 × 转向（无前进） | `(0, ±1, -1/0/+1)` | **6** |

## 位置查表

`TerrainPositionLookup`（与 Isaac Lab 同思路）：

```text
row = floor(root_x / terrain_length)
col = floor(root_y / terrain_width)
category = terrain.terrain_type[row, col]   # 网格外 → 按 flat 处理
```

斜坡格子跑进楼梯格子 → heading **开**（并立刻重采 heading 目标）；  
楼梯格子跑回斜坡 → heading **关**，速度按斜坡上限裁剪。

## 重采样流程

每 `commands.resampling_time` 秒：

1. 按 iteration 更新全局课程与楼梯上限  
2. 用**当前位置**查地形类别  
3. 在「全局 ∩ 地形上限」内均匀采样 `vx, vy`  
4. 楼梯：采样 `heading`；非楼梯：采样 `yaw`  
5. `||[vx,vy]|| < min_norm`（默认 0.2）则线速度置零  
6. 按概率施加极速 / 站立 / 转圈（当前脚下是楼梯时跳过）  
7. 再次硬裁剪到当前地形区间  

每控制步：`update_step()`  

1. 再查一次位置 → 更新限速 / heading 开关  
2. 新进入楼梯则补采 heading 目标  
3. 把 `vx,vy,yaw` 裁到当前地形上限  
4. 仅对脚下为楼梯的 env：

```text
yaw = clip(stiffness * wrap(heading_target - robot_heading), yaw_lo, yaw_hi)
```

站立 / 转圈 env 保留直接 yaw，不进 heading 闭环。

同时维护本局相对 `env_origins` 的**最远距离** `max_move_distance`（每步 `max`），供地形难度课程使用。

## 地形难度课程（最远距离）

与 Isaac Lab 一致：升级看本局走过的**峰值距离**，不是 reset 瞬间的位置。

```text
move_up   = max_move_distance > env_length / 2   # 最远曾走出半格 ≈ 踩到邻格
move_down = max_move_distance < ||cmd_xy|| * episode_s * 0.5 且非 move_up
```

实现：`rl_gym_cmd.update_step()` 累计峰值；各任务 `_update_terrain_curriculum` 读 `episode_max_distance`，再用 `reset_max_move_distance` 清零。中途重采命令**不会**清掉峰值。

## 任务侧接入方式

```python
from legged_gym.utils.rl_gym_cmd import attach_command_manager, log_terrain_level_stats

def _resample_commands(self, env_ids):
    attach_command_manager(self).resample(env_ids)

def _post_physics_step_callback(self):
    env_ids = (...)
    self._resample_commands(env_ids)
    attach_command_manager(self).update_step()
    ...
```

常用可调字段（写在各任务 `commands` 配置里）：

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `heading_terrains` | `("stairs_up", "stairs_down")` | 启用 heading 的地形 |
| `stand_prob` | `0.05` | 原地站立概率 |
| `spin_prob` | `0.05` | 原地转圈概率 |
| `limit_vel_prob` | `0.15` | 边界极速概率 |
| `min_norm` | `0.2` | 过小线速度清零阈值 |
| `heading_control_stiffness` | `0.5` | 航向误差 → yaw 增益 |

## 与主 README 的关系

主 [`README.md`](README.md) 负责仓库总览与训练命令；本文档专门说明共享命令采样库与地形配比。旧 README 底部的临时需求条目已落实到本文件与代码中。
