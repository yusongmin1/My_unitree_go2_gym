from sim2sim_config_loader import load_cfg
A2_Cts_Cfg_Yu = load_cfg(
    "legged_gym/envs/A2_Cts/A2_Cts_Config.py",
    "A2_Cts_Cfg_Yu",
)
import math
import numpy as np
import mujoco, mujoco.viewer
from collections import deque
from scipy.spatial.transform import Rotation as R
from legged_gym import LEGGED_GYM_ROOT_DIR
import torch
import time
from viewer_utils import VelocityArrowViewer

# 命令最大值：前进 4.0；档位每档 +0.5 m/s
x_vel_max, y_vel_max, yaw_vel_max = 4.0, 1.0, 1.5
A2_GEARS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

# MuJoCo body-tree qpos: FL,RL,FR,RR → Isaac/policy: FL,FR,RL,RR
ISAAC_FROM_MJ = np.array([0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11], dtype=np.int64)
ISAAC_DOF_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]


def default_dof_pos_from_cfg(cfg) -> np.ndarray:
    angles = cfg.init_state.default_joint_angles
    return np.array([angles[n] for n in ISAAC_DOF_NAMES], dtype=np.double)

def get_obs(data,model):
    '''Extracts an observation; remaps joints to Isaac Gym order (FL,FR,RL,RR).'''
    q_mj = data.qpos[7:19].astype(np.double)
    dq_mj = data.qvel[6:].astype(np.double)
    q = q_mj[ISAAC_FROM_MJ]
    dq = dq_mj[ISAAC_FROM_MJ]
    quat = data.qpos[3:7].astype(np.double)[[1, 2, 3, 0]]
    r = R.from_quat(quat)
    v = r.apply(data.qvel[:3], inverse=True).astype(np.double)  # In the base frame
    omega = data.qvel[3:6].astype(np.double)  # freejoint angvel already body frame
    gvec = r.apply(np.array([0., 0., -1.]), inverse=True).astype(np.double)
    base_pos = data.qpos[0:3].astype(np.double)
    # A2 MJCF has no separate *foot* bodies (contact spheres live on calf); keep safe defaults
    foot_positions = []
    foot_forces = 0.0
    for i in range(model.nbody):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        if "foot" in body_name or body_name.endswith("_calf"):
            foot_positions.append(data.xpos[i][2].copy().astype(np.double))
            foot_forces = data.cfrc_ext[i][2].copy().astype(np.double)
    return (q, dq, quat, v, omega, gvec, base_pos, foot_positions, foot_forces)

def pd_control(target_q, q, kp, target_dq, dq, kd, cfg):
    '''Calculates torques from position commands
    '''
    torque_out = (target_q + cfg.robot_config.default_dof_pos - q ) * kp + (target_dq - dq)* kd
    return torque_out


def run_mujoco(policy, cfg):
    """
    Run the Mujoco simulation using the provided policy and configuration.

    Args:
        policy: The policy used for controlling the simulation.
        cfg: The configuration object containing simulation settings.

    Returns:
        None
    """
    # 初始化手柄/键盘输入 + 箭头绘制工具（手柄优先，无手柄回退键盘）
    # A2：vx 最大 4 m/s，档位 0.5→4.0 每档 +0.5；LB/RB 降/升档
    vel_arrow = VelocityArrowViewer(max_cmd=(x_vel_max, y_vel_max, yaw_vel_max),
                                    gears=A2_GEARS)
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)

    model.opt.timestep = cfg.sim_config.dt

    data = mujoco.MjData(model)
    num_actuated_joints = cfg.env.num_actions  # This should match the number of actuated joints in your model
    # qpos = MuJoCo FL,RL,FR,RR; default_dof_pos = Isaac FL,FR,RL,RR
    qpos_mj = np.zeros(num_actuated_joints, dtype=np.double)
    qpos_mj[ISAAC_FROM_MJ] = cfg.robot_config.default_dof_pos
    data.qpos[-num_actuated_joints:] = qpos_mj

    mujoco.mj_step(model, data)

    # 使用官方 mujoco.viewer（支持 user_scn 绘制箭头）
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -45
        viewer.cam.lookat[:] = np.array([0.0, -0.25, 0.824])

        target_q = np.zeros((cfg.env.num_actions), dtype=np.double)

        action = np.zeros((cfg.env.num_actions), dtype=np.double)

        hist_obs = deque()
        for _ in range(6):
            hist_obs.append(np.zeros([1, 45], dtype=np.double))

        count_lowlevel = 1


        np.set_printoptions(formatter={'float': '{:0.4f}'.format})
        policy_input = np.zeros([1, cfg.env.num_observations*6], dtype=np.float32)

        sim_step = 0
        while True:  # 无限循环，直到手动关闭程序
            # 每帧更新命令（手柄优先，无手柄则用键盘累积值）
            step_start = time.time()  # 实时同步：记录本步开始时间
            cmd = vel_arrow.update_cmd()
            x_vel_cmd, y_vel_cmd, yaw_vel_cmd = cmd[0], cmd[1], cmd[2]

            # Obtain an observation
            q, dq, quat, v, omega, gvec, base_pos, foot_positions, foot_forces = get_obs(data, model)

            # 1000hz -> 100hz
            if count_lowlevel % cfg.sim_config.decimation == 0:

                obs = np.zeros([1, 45], dtype=np.float32)

                obs[0, 0] = x_vel_cmd * cfg.normalization.obs_scales.lin_vel
                obs[0, 1] = y_vel_cmd * cfg.normalization.obs_scales.lin_vel
                obs[0, 2] = yaw_vel_cmd * cfg.normalization.obs_scales.ang_vel
                obs[0, 3:6] = omega * cfg.normalization.obs_scales.ang_vel
                obs[0, 6:9] = gvec

                obs[0, 9:21] = (q - cfg.robot_config.default_dof_pos) * cfg.normalization.obs_scales.dof_pos
                obs[0, 21:33] = dq * cfg.normalization.obs_scales.dof_vel
                obs[0, 33:45] = action
                obs = np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations)

                hist_obs.append(obs)
                hist_obs.popleft()

                # policy 输入 = 6 帧 obs 拼接（前 5 帧喂 student_encoder，最后 1 帧为当前 obs）
                for i in range(6):
                    policy_input[0, i * 45 : (i + 1) * 45] = hist_obs[i][0, :]

                action[:] = policy(torch.tensor(policy_input))[0].detach().numpy()
                action = np.clip(action, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)

                target_q = action * cfg.control.action_scale

            target_dq = np.zeros((cfg.env.num_actions), dtype=np.double)

            # Generate PD control
            if sim_step <100:
                tau = pd_control(np.zeros((cfg.env.num_actions)), q, cfg.robot_config.kps,
                                target_dq, dq, cfg.robot_config.kds, cfg)  # Calc torques
                tau = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)  # Clamp torques
            else:
                tau = pd_control(target_q, q, cfg.robot_config.kps,
                                target_dq, dq, cfg.robot_config.kds, cfg)  # Calc torques
                tau = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)  # Clamp torques

            data.ctrl = tau
            applied_tau = data.actuator_force

            mujoco.mj_step(model, data)

            # 绘制速度箭头（绿色=目标命令，蓝色=实际速度）并刷新 viewer
            vel_arrow.draw_arrows(viewer, data)
            viewer.sync()
            # 实时同步：若本步耗时小于仿真步长则等待补足，防止加速播放
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
            count_lowlevel += 1
            sim_step += 1
            idx = 5
            dof_pos_target = target_q + cfg.robot_config.default_dof_pos


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Deployment script.')
    parser.add_argument('--load_model', type=str, default=f'{LEGGED_GYM_ROOT_DIR}/logs/a2_cts/exported/policies/policy_cts.pt',help='Run to load from.')
    parser.add_argument('--terrain', action='store_true', help='use stairs scene instead of flat')
    args = parser.parse_args()

    class Sim2simCfg(A2_Cts_Cfg_Yu):
        class sim_config:
            # 地图复用 go2/go2/scene.xml（resources/robots/a2/scene.xml）；--terrain 用 scene_stairs.xml
            mujoco_model_path = (
                f'{LEGGED_GYM_ROOT_DIR}/resources/robots/a2/scene_stairs.xml'
                if args.terrain
                else f'{LEGGED_GYM_ROOT_DIR}/resources/robots/a2/scene.xml'
            )
            sim_duration = 120.0
            dt = 0.005
            decimation = 4

        class robot_config:
            # PD in Isaac order；default 与训练 cfg 同源
            kps = np.array([100, 100, 150, 100, 100, 150, 100, 100, 150, 100, 100, 150], dtype=np.double)
            kds = np.array([4, 4, 6, 4, 4, 6, 4, 4, 6, 4, 4, 6], dtype=np.double)
            tau_limit = np.array([120, 120, 180, 120, 120, 180, 120, 120, 180, 120, 120, 180], dtype=np.double)
            default_dof_pos = default_dof_pos_from_cfg(A2_Cts_Cfg_Yu)


    cfg = Sim2simCfg()
    print("[a2 sim2sim] default_dof_pos (Isaac FL,FR,RL,RR):", cfg.robot_config.default_dof_pos)
    policy = torch.jit.load(args.load_model)
    run_mujoco(policy, cfg)
