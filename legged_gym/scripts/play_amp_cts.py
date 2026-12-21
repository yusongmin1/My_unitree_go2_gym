import sys
from legged_gym import LEGGED_GYM_ROOT_DIR
import os
import sys
from legged_gym import LEGGED_GYM_ROOT_DIR

import isaacgym
import matplotlib
matplotlib.use('TkAgg')  # 本机 Qt 的 xcb 插件不可用，必须在 legged_gym.utils（内部 import pyplot）之前指定后端
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger,export_policy_as_cts

import numpy as np
import torch


def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 100)
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    # env_cfg.domain_rand.randomize_friction = False
    # env_cfg.domain_rand.randomize_base_mass = False
    # env_cfg.domain_rand.randomize_base_com = False
    # env_cfg.domain_rand.randomize_pd_gains = False
    # env_cfg.domain_rand.randomize_link_mass = False
    env_cfg.commands.resampling_time=10000000.0
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.push_towards_goal = False
    env_cfg.commands.heading_command= False
    env_cfg.env.test = True

    # prepare environment
    env ,_= task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    print(env)
    obs, privileged_buf, obs_hist_buf, critic_obs_buf= env.get_observations()
    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)

    # --teacher 参数：回放用 teacher 策略（特权观测输入）；默认 student。导出始终是 student。
    USE_TEACHER = getattr(args, 'teacher', False) or ('--teacher' in sys.argv)
    if USE_TEACHER:
        _model = ppo_runner.alg.model
        _model.eval()
        def policy(obs, history, priv_obs):
            with torch.no_grad():
                latent = _model.teacher_encoder(priv_obs)
                return _model.actor(torch.cat([latent, obs], dim=1))
        print('[play_amp_cts] 使用 teacher 策略回放（导出仍为 student）')
    else:
        _act_inference = ppo_runner.get_inference_policy(device=env.device)
        def policy(obs, history, priv_obs):
            return _act_inference(obs, history)
        print('[play_amp_cts] 使用 student 策略回放')

    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_cts(ppo_runner.alg.model, path)
        print('Exported policy as jit script to: ', path)
    logger = Logger(env.dt)
    robot_index = 0 # which robot is used for logging
    joint_index = 2 # which joint is used for logging
    stop_state_log = 400 # number of steps before plotting states
    stop_rew_log = 800 # number of steps before print average episode rewards
    camera_position = np.array(env_cfg.viewer.pos, dtype=np.float64)
    camera_vel = np.array([1., 1., 0.])
    camera_direction = np.array(env_cfg.viewer.lookat) - np.array(env_cfg.viewer.pos)
    img_idx = 0

    for i in range(10*int(env.max_episode_length)):
        env.commands[:, 0]=4.0
        env.commands[:, 1]=0.
        env.commands[:, 2]=0.
        actions = policy(obs.detach(), obs_hist_buf.detach(), privileged_buf.detach())
        obs, privileged_obs, obs_hist_buf, critic_obs, _, _, _, _, _ = env.step(actions.detach())
        privileged_buf = privileged_obs
        # print(obs[0])
        # print(env.commands[0],env.landing_poses[0],env.was_in_flight[0],env.has_jumped[0])
        if RECORD_FRAMES:
                    if i % 2:
                        filename = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'frames', f"{img_idx}.png")
                        env.gym.write_viewer_image_to_file(env.viewer, filename)
                        img_idx += 1 
        if MOVE_CAMERA:
            camera_position += camera_vel * env.dt
            env.set_camera(camera_position, camera_position + camera_direction)

        if i < stop_state_log:
            logger.log_states(
                {
                    'dof_pos_target': actions[robot_index, joint_index].item() * env.cfg.control.action_scale,
                    'dof_pos': env.dof_pos[robot_index, joint_index].item(),
                    'dof_vel': env.dof_vel[robot_index, joint_index].item(),
                    'dof_torque': env.torques[robot_index, joint_index].item(),
                    'command_x': env.commands[robot_index, 0].item(),
                    'command_y': env.commands[robot_index, 1].item(),
                    'command_yaw': env.commands[robot_index, 2].item(),
                    'base_vel_x': env.base_lin_vel[robot_index, 0].item(),
                    'base_vel_y': env.base_lin_vel[robot_index, 1].item(),
                    'base_vel_z': env.base_lin_vel[robot_index, 2].item(),
                    'base_vel_yaw': env.base_ang_vel[robot_index, 2].item(),
                    'contact_forces_z': env.contact_forces[robot_index, env.feet_indices, 2].cpu().numpy()
                }
            )

if __name__ == '__main__':
    EXPORT_POLICY = True
    RECORD_FRAMES = False
    MOVE_CAMERA = False
    args = get_args()
    play(args)
