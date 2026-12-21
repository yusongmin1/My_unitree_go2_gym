# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""AMP+CTS high-speed run with RLvRL grid adaptive velocity curriculum.

No ``rl_gym_cmd``; commands come from ``RewardThresholdCurriculum``.
"""

from __future__ import annotations

import numpy as np
import torch
from isaacgym.torch_utils import quat_rotate_inverse, torch_rand_float

from legged_gym.envs.Go2_AMP_Cts.Go2_AMP_Cts import Go2_AMP_Cts_Robot
from legged_gym.envs.Go2_AMP_Cts_Run.Go2_AMP_Cts_Run_Config import Go2_AMP_Cts_Run_Cfg_Yu
from legged_gym.utils.grid_curriculum import RewardThresholdCurriculum


class Go2_AMP_Cts_Run_Robot(Go2_AMP_Cts_Robot):
    def __init__(self, cfg: Go2_AMP_Cts_Run_Cfg_Yu, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self._init_command_distribution()

    def _init_command_distribution(self):
        """RLvRL grid: (vx, vy, yaw) bins; seed low-speed envelope then expand on success."""
        cmd = self.cfg.commands
        self.grid_curriculum = RewardThresholdCurriculum(
            seed=int(getattr(cmd, "curriculum_seed", 100)),
            x_vel=(cmd.limit_vel_x[0], cmd.limit_vel_x[1], int(cmd.x_vel_bins)),
            y_vel=(cmd.limit_vel_y[0], cmd.limit_vel_y[1], int(cmd.y_vel_bins)),
            yaw_vel=(cmd.limit_vel_yaw[0], cmd.limit_vel_yaw[1], int(cmd.yaw_vel_bins)),
        )
        self.env_command_bins = np.zeros(self.num_envs, dtype=np.int64)
        low = np.array([
            self.command_ranges["lin_vel_x"][0],
            self.command_ranges["lin_vel_y"][0],
            self.command_ranges["ang_vel_yaw"][0],
        ], dtype=np.float64)
        high = np.array([
            self.command_ranges["lin_vel_x"][1],
            self.command_ranges["lin_vel_y"][1],
            self.command_ranges["ang_vel_yaw"][1],
        ], dtype=np.float64)
        self.grid_curriculum.set_to(low=low, high=high, value=1.0)
        if self.grid_curriculum.weights.sum() <= 0:
            self.grid_curriculum.weights[len(self.grid_curriculum) // 2] = 1.0

    def _prepare_reward_function(self):
        super()._prepare_reward_function()
        self.command_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in list(self.reward_scales.keys())
            + ["lin_vel_raw", "ang_vel_raw", "lin_vel_residual", "ang_vel_residual", "ep_timesteps"]
        }

    def compute_reward(self):
        """Same as AMP_Cts, plus accumulate ``command_sums`` for grid curriculum."""
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
            self.command_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
            self.command_sums["termination"] += rew
        self.command_sums["lin_vel_raw"] += self.base_lin_vel[:, 0]
        self.command_sums["ang_vel_raw"] += self.base_ang_vel[:, 2]
        self.command_sums["lin_vel_residual"] += (self.base_lin_vel[:, 0] - self.commands[:, 0]) ** 2
        self.command_sums["ang_vel_residual"] += (self.base_ang_vel[:, 2] - self.commands[:, 2]) ** 2
        self.command_sums["ep_timesteps"] += 1

    def _post_physics_step_callback(self):
        """Resample via grid curriculum only — no ``rl_gym_cmd.update_step``."""
        env_ids = (
            self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0
        ).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots and (
            self.common_step_counter % self.cfg.domain_rand.push_interval == 0
        ):
            self._push_robots()

    def _resample_commands(self, env_ids):
        """Sample (vx, vy, yaw) from RLvRL RewardThresholdCurriculum and expand on success."""
        if len(env_ids) == 0:
            return

        if not getattr(self.cfg.commands, "command_curriculum", False):
            self.commands[env_ids, 0] = torch_rand_float(
                self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1],
                (len(env_ids), 1), device=self.device).squeeze(1)
            self.commands[env_ids, 1] = torch_rand_float(
                self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1],
                (len(env_ids), 1), device=self.device).squeeze(1)
            self.commands[env_ids, 2] = torch_rand_float(
                self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1],
                (len(env_ids), 1), device=self.device).squeeze(1)
            self.commands[env_ids, :2] *= (
                torch.norm(self.commands[env_ids, :2], dim=1) > 0.2
            ).unsqueeze(1)
            return

        timesteps = int(self.cfg.commands.resampling_time / self.dt)
        ep_len = min(int(self.max_episode_length), timesteps)
        env_ids_np = env_ids.cpu().numpy()
        old_bins = self.env_command_bins[env_ids_np]

        lin_vel_rewards = (self.command_sums["tracking_lin_vel"][env_ids] / ep_len).cpu().numpy()
        ang_vel_rewards = (self.command_sums["tracking_ang_vel"][env_ids] / ep_len).cpu().numpy()
        lin_thr = self.cfg.commands.forward_curriculum_threshold * self.reward_scales["tracking_lin_vel"]
        ang_thr = self.cfg.commands.yaw_curriculum_threshold * self.reward_scales["tracking_ang_vel"]

        active = (self.command_sums["ep_timesteps"][env_ids] > 0).cpu().numpy()
        if np.any(active):
            self.grid_curriculum.update(
                old_bins[active],
                lin_vel_rewards[active],
                ang_vel_rewards[active],
                lin_thr,
                ang_thr,
                local_range=float(getattr(self.cfg.commands, "local_range", 0.5)),
            )

        new_commands, new_bin_inds = self.grid_curriculum.sample(batch_size=len(env_ids))
        self.env_command_bins[env_ids_np] = new_bin_inds
        self.commands[env_ids, :3] = torch.as_tensor(new_commands, device=self.device, dtype=torch.float)
        self.commands[env_ids, 3] = 0.0
        self.commands[env_ids, :2] *= (
            torch.norm(self.commands[env_ids, :2], dim=1) > 0.2
        ).unsqueeze(1)

        for key in self.command_sums.keys():
            self.command_sums[key][env_ids] = 0.0

    def update_command_curriculum(self, env_ids):
        """Grid expands inside ``_resample_commands``; disable legacy uniform expand."""
        return

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)

        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)

        if self.cfg.domain_rand.randomize_pd_gains:
            self.p_gains_multiplier[env_ids, :] = torch_rand_float(
                self.cfg.domain_rand.stiffness_multiplier_range[0],
                self.cfg.domain_rand.stiffness_multiplier_range[1],
                (len(env_ids), self.num_actions), device=self.device)
            self.d_gains_multiplier[env_ids, :] = torch_rand_float(
                self.cfg.domain_rand.damping_multiplier_range[0],
                self.cfg.domain_rand.damping_multiplier_range[1],
                (len(env_ids), self.num_actions), device=self.device)
            self.torques_multiplier[env_ids, :] = torch_rand_float(
                self.cfg.domain_rand.torque_multiplier_range[0],
                self.cfg.domain_rand.torque_multiplier_range[1],
                (len(env_ids), self.num_actions), device=self.device)

        self.last_last_actions[env_ids] = 0.
        self.actions[env_ids] = 0.
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1

        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            )
            self.episode_sums[key][env_ids] = 0.

        if self.cfg.terrain.mesh_type == "trimesh" and hasattr(self, "terrain_levels"):
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())

        # 网格课程进度（不要打硬上限 10，打“已解锁”前沿）
        w = self.grid_curriculum.weights
        active = w > 0
        n_active = int(np.sum(active))
        ep = self.extras["episode"]
        ep["command_area"] = n_active / max(len(w), 1)
        ep["cmd_grid_active_bins"] = float(n_active)
        if n_active > 0:
            gx = self.grid_curriculum.grid[0, active]
            gy = self.grid_curriculum.grid[1, active]
            gz = self.grid_curriculum.grid[2, active]
            ep["cmd_grid_max_x"] = float(np.max(np.abs(gx)))
            ep["cmd_grid_max_y"] = float(np.max(np.abs(gy)))
            ep["cmd_grid_max_yaw"] = float(np.max(np.abs(gz)))
        else:
            ep["cmd_grid_max_x"] = 0.0
            ep["cmd_grid_max_y"] = 0.0
            ep["cmd_grid_max_yaw"] = 0.0
        # 当前 batch 实际下发的命令幅值
        ep["cmd_x_abs_mean"] = torch.mean(torch.abs(self.commands[:, 0]))
        ep["cmd_y_abs_mean"] = torch.mean(torch.abs(self.commands[:, 1]))
        ep["cmd_yaw_abs_mean"] = torch.mean(torch.abs(self.commands[:, 2]))
        ep["cmd_x_abs_max"] = torch.max(torch.abs(self.commands[:, 0]))
        ep["cmd_yaw_abs_max"] = torch.max(torch.abs(self.commands[:, 2]))

        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        self.base_quat[env_ids] = self.root_states[env_ids, 3:7]
        self.projected_gravity[env_ids] = quat_rotate_inverse(
            self.base_quat[env_ids], self.gravity_vec[env_ids])
        self.base_lin_vel[env_ids] = quat_rotate_inverse(
            self.base_quat[env_ids], self.root_states[env_ids, 7:10])
        self.base_ang_vel[env_ids] = quat_rotate_inverse(
            self.base_quat[env_ids], self.root_states[env_ids, 10:13])
        self.obs_hist_buf[env_ids] = 0
