# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Go2 AMP+CTS high-speed run: rough ±3cm terrain + RLvRL grid velocity curriculum.

Does not use ``rl_gym_cmd``; command sampling is RewardThresholdCurriculum
(https://github.com/Improbable-AI/rapid-locomotion-rl).
"""

import glob

from legged_gym.envs.Go2_AMP_Cts.Go2_AMP_Cts_Config import Go2_AMP_Cts_Cfg_Yu, Go2_AMP_Cts_PPO_Yu

MOTION_FILES = glob.glob('datasets/glm-5.2/*')


class Go2_AMP_Cts_Run_Cfg_Yu(Go2_AMP_Cts_Cfg_Yu):
    class terrain(Go2_AMP_Cts_Cfg_Yu.terrain):
        mesh_type = 'trimesh'
        curriculum = False
        # 15 类 proportions，仅最后一格：纯粗糙地 ±rough_height
        terrain_proportions = [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1.0]
        terrain_names = (
            "smooth_slope", "rough_slope", "stairs_down", "stairs_up", "obstacles",
            "flat", "gap", "stones", "stones2", "stones1", "bridge", "hurdle", "ramp",
            "stairs_half_a", "rough",
        )
        rough_height = 0.03  # [m] ±3cm
        add_roughness = False
        measure_heights = True
        max_init_terrain_level = 0
        num_rows = 10
        num_cols = 20

    class commands(Go2_AMP_Cts_Cfg_Yu.commands):
        # 关闭 rl_gym_cmd / 旧均匀扩速；启用 RLvRL 网格课程
        curriculum = False
        command_curriculum = True
        heading_command = False
        resampling_time = 10.0
        curriculum_seed = 100
        forward_curriculum_threshold = 0.8
        yaw_curriculum_threshold = 0.5
        # 网格绝对上限（对齐 RLvRL legged_robot_config.py）
        limit_vel_x = [-10.0, 10.0]
        limit_vel_y = [-0.6, 0.6]
        limit_vel_yaw = [-10.0, 10.0]
        # 网格分辨率（对齐 RLvRL _init_command_distribution: 51 / 2 / 51）
        x_vel_bins = 51
        y_vel_bins = 2
        yaw_vel_bins = 51
        local_range = 0.5
        # 初始可采样包络（对齐 go1/mini_cheetah_config：±0.6；成功后向邻域扩张）
        class ranges(Go2_AMP_Cts_Cfg_Yu.commands.ranges):
            lin_vel_x = [-0.6, 0.6]
            lin_vel_y = [-0.6, 0.6]
            ang_vel_yaw = [-1.0, 1.0]
            heading = [-3.14, 3.14]


class Go2_AMP_Cts_Run_PPO_Yu(Go2_AMP_Cts_PPO_Yu):
    runner_class_name = 'OnPolicyRunnerCTSAMP'

    class runner(Go2_AMP_Cts_PPO_Yu.runner):
        experiment_name = 'go2_amp_cts_run'
        amp_motion_files = MOTION_FILES
