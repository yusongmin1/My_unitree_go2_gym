"""Flat Go2 task. Only TO's Go2 stand and trot clips feed the AMP prior."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from supermimic.envs.amp_world_model import AmpWorldModelEnv, contact_features
from supermimic.go2 import LIMITS, MIN_HEIGHT, fallen_poses, load_clips


# Match the short motion rollouts in the shared runner. Fall starts occupy
# disjoint ranks and never become discriminator demonstrations.
@dataclass
class Go2Curriculum:
  index: int = 0
  streak: int = 0
  recovery_start: int | None = None

  @property
  def stage(self):
    return SimpleNamespace(
      name=f"go2_recovery_{10 * self.index}", recovery=self.index / 10
    )

  def apply(self, env):
    env.recovery_fraction = self.stage.recovery

  def observe(self, rates, step):
    if self.index >= 4:
      return False
    ok = rates["stand"] >= 0.8 and rates["walk"] >= 0.7
    self.streak = self.streak + 1 if ok else 0
    if self.streak < 2:
      return False
    self.streak = 0
    self.index += 1
    if self.recovery_start is None:
      self.recovery_start = step
    return True

  def force(self, steps):
    if self.recovery_start is None:
      return 0.0
    return max(0.0, 80.0 - 10.0 * ((steps - self.recovery_start) // 12000))


def walk_focus(recovery_fraction):
  """Remove the extra forward bias after two locomotion promotions."""
  return max(0.0, 1.0 - 5 * recovery_fraction)


class MotionBank:
  def __init__(self, directory, names, device):
    clips = load_clips(directory, names)
    self.names = [c[0] for c in clips]
    self.weights = torch.tensor([c[1] for c in clips], device=device)
    self.cmd = torch.tensor(np.stack([c[2] for c in clips]), device=device)
    self.limits = self.cmd.new_tensor(LIMITS)
    self.directions = self.cmd / (self.cmd.abs() / self.limits).amax(
      1, keepdim=True
    ).clamp_min(1e-6)
    self.length = torch.tensor([len(c[3]) for c in clips], device=device)
    self.offset = self.length.cumsum(0) - self.length
    self.frames = torch.tensor(np.concatenate([c[3] for c in clips]), device=device)
    self.device = device
    # Only the initial state comes from TO. Keep the discriminator on all clips.
    straight = (self.cmd[:, 0] > 0.45) & (self.cmd[:, 1:] == 0).all(1)
    f = self.frames
    v = quat_apply_inverse(yaw_quat(f[:, 3:7]), f[:, 7:10])
    valid = (
      straight.repeat_interleave(self.length, output_size=len(f))
      & (f[:, 2] > 0.2)
      & (f[:, 4:6].square().sum(1) < 0.05)
      & (v[:, 0] >= 0.4)
      & (v[:, 0] <= 1.1)
      & (v[:, 1].abs() < 0.15)
    )
    self.walk_frames = f[valid]
    self.walk_vx = v[valid, 0]
    if not len(self.walk_frames):
      raise ValueError(f"No upright forward Go2 trot frames in {directory}")

  def starts(self, forward):
    n = len(forward)
    clips = self.sample(n)
    frames = self.frames[self.frame_indices(clips)]
    cmd = self.cmd[clips].clamp(-self.limits, self.limits)
    idx = torch.randint(len(self.walk_frames), (n,), device=self.device)
    walk_cmd = torch.zeros_like(cmd)
    walk_cmd[:, 0] = self.walk_vx[idx]
    return (
      torch.where(forward[:, None], self.walk_frames[idx], frames),
      torch.where(forward[:, None], walk_cmd, cmd),
    )

  def sample(self, n):
    return torch.multinomial(self.weights, n, replacement=True)

  def frame_indices(self, ids):
    # Keep the next expert frame inside the same clip.
    return (
      self.offset[ids]
      + (torch.rand(len(ids), device=self.device) * (self.length[ids] - 1)).long()
    )

  def expert(self, n):
    idx = self.frame_indices(self.sample(n))
    return torch.cat([self.frames[idx, 13:], self.frames[idx + 1, 13:]], 1)

  def commands(self, n, focus=0.0):
    direction = self.directions[self.sample(n)]
    cmd = (direction * torch.rand(n, 1, device=self.device)).clamp(
      -self.limits, self.limits
    )
    if focus:
      choice = torch.rand(n, device=self.device)
      walk = torch.zeros_like(cmd)
      walk[:, 0].uniform_(0.35, 0.85)
      cmd = torch.where((choice < 0.75 * focus)[:, None], 0.0, cmd)
      cmd = torch.where((choice < 0.60 * focus)[:, None], walk, cmd)
    return cmd


class Go2Command(UniformVelocityCommand):
  def _resample_command(self, env_ids):
    if not len(env_ids):
      return
    env = self._env
    cmd = env.bank.commands(len(env_ids), walk_focus(env.recovery_fraction))
    fixed = env.fixed_command[env_ids]
    self.vel_command_b[env_ids] = torch.where(torch.isfinite(fixed), fixed, cmd)


class Go2CommandCfg(UniformVelocityCommandCfg):
  def build(self, env):
    return Go2Command(self, env)


def init_go2(env, env_ids, directory, xml, evaluate, window):
  from src.tasks.amp_loco.mdp.terminations import DelayedTerminationManager

  del env_ids
  names = env.scene["robot"].joint_names
  env.bank = MotionBank(directory, names, env.device)
  print(f"Go2 TO: {len(env.bank.names)} clips from {directory}", flush=True)
  env.falls = torch.tensor(fallen_poses(xml, names, env.cfg.seed), device=env.device)
  env.amp_rank = torch.randperm(env.num_envs, device=env.device)
  env.fixed_command = torch.full((env.num_envs, 3), torch.nan, device=env.device)
  env.amp_horizon = torch.full(
    (env.num_envs,), env.max_episode_length, device=env.device, dtype=torch.long
  )
  env.recovery_fraction = 1.0 if evaluate else 0.0
  env.motion_window = window
  env.termination_manager = DelayedTerminationManager(
    env.termination_manager, torch.zeros_like(env.amp_rank, dtype=torch.bool), 250
  )


def reset_go2(env, env_ids):
  robot = env.scene["robot"]
  bank = env.bank
  tm = env.termination_manager
  rank = env.amp_rank[env_ids]
  recovery = rank < int(env.num_envs * env.recovery_fraction)
  focus = walk_focus(env.recovery_fraction)
  short = ~recovery & (rank >= env.num_envs - int(env.num_envs * (0.25 + 0.25 * focus)))
  tm._delay_env_mask[env_ids] = recovery
  tm._delay_counters[env_ids] = 0
  env.fixed_command[env_ids] = torch.nan
  env.amp_horizon[env_ids] = env.max_episode_length
  reset_scene_to_default(env, env_ids)
  ids = env_ids[short]
  if len(ids):
    forward = rank[short] >= env.num_envs - int(env.num_envs * 0.4 * focus)
    frames, cmd = bank.starts(forward)
    root = frames[:, :13].clone()
    root[:, :2] = 0
    root[:, :3] += env.scene.env_origins[ids]
    robot.write_root_state_to_sim(root, env_ids=ids)
    jitter = torch.where(forward[:, None], 0.03, 0.1)
    q = frames[:, 13:25] + torch.empty_like(frames[:, 13:25]).uniform_(-1, 1) * jitter
    low, high = robot.data.soft_joint_pos_limits[ids].unbind(-1)
    robot.write_joint_state_to_sim(q.clamp(low, high), frames[:, 25:], env_ids=ids)
    env.fixed_command[ids] = cmd
    # Forward starts brake within ~13 steps under the standing policy. Keep
    # at least one complete dynamics window without crossing a reset.
    low = max(15, env.motion_window)
    walk_len = torch.randint(low, low + 7, (len(ids),), device=env.device)
    mixed_len = torch.randint(48, 81, (len(ids),), device=env.device)
    env.amp_horizon[ids] = torch.where(forward, walk_len, mixed_len.clamp_min(low))
  ids = env_ids[recovery]
  if len(ids):
    pose = env.falls[torch.randint(len(env.falls), (len(ids),), device=env.device)]
    root = pose.new_zeros((len(ids), 13))
    root[:, :3] = env.scene.env_origins[ids]
    root[:, 2] += pose[:, 0]
    root[:, 3:7] = pose[:, 1:5]
    robot.write_root_state_to_sim(root, env_ids=ids)
    robot.write_joint_state_to_sim(
      pose[:, 5:], torch.zeros_like(pose[:, 5:]), env_ids=ids
    )
    env.fixed_command[ids] = 0.0


def recovery_progress(env):
  data = env.scene["robot"].data
  h = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return recovery_score(h, data.projected_gravity_b[:, 2]) * (
    env.termination_manager._delay_counters > 0
  )


def recovery_score(height, gravity_z):
  # Reward rotating upright as well as lifting the trunk. Inverted poses
  # can be high, and a squared tilt alone cannot distinguish up from down.
  return -(1 + gravity_z) * 0.5 - (1 - height / 0.278).clamp(0, 1)


def make_go2_cfg(args, *, probe=False):
  from src.assets.robots.unitree_go2.go2_constants import GO2_XML
  from src.tasks.amp_loco.config.go2.env_cfgs import go2_amp_flat_env_cfg

  from supermimic.runners.amp_curriculum import motion_timeout

  cfg = go2_amp_flat_env_cfg()
  cfg.curriculum.clear()
  cfg.events.pop("push_robot", None)
  cfg.terminations["bad_base_height"].params["minimum_height"] = MIN_HEIGHT
  if probe:
    for k in ("init_motion_loader", "recovery_assist_force"):
      cfg.events.pop(k, None)
    cfg.events["reset_from_motion"] = EventTermCfg(
      func=reset_scene_to_default, mode="reset"
    )
    return cfg
  cfg.events["init_motion_loader"] = EventTermCfg(
    func=init_go2,
    mode="startup",
    params={
      "directory": args.to_dir,
      "xml": str(GO2_XML.with_name("scene_go2.xml")),
      "evaluate": bool(args.eval_recovery),
      "window": getattr(args, "wm_horizon", 12) + 1,
    },
  )
  cfg.events["reset_from_motion"] = EventTermCfg(func=reset_go2, mode="reset")
  cfg.terminations["time_out"].func = motion_timeout
  cfg.rewards["recovery_progress"] = RewardTermCfg(func=recovery_progress, weight=1.0)
  for key in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
    term = cfg.rewards[key]
    term.params["fn"] = term.func
    term.func = track_when_upright
  if args.eval_recovery:
    cfg.events.pop("recovery_assist_force")
    cfg.observations["actor"].enable_corruption = False
  x, y, w = LIMITS
  cfg.commands["twist"] = Go2CommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 8.0),
    heading_command=False,
    ranges=Go2CommandCfg.Ranges(
      lin_vel_x=(-x, x), lin_vel_y=(-y, y), ang_vel_z=(-w, w)
    ),
  )
  return cfg


def track_when_upright(env, fn, std, command_name):
  return fn(env, std=std, command_name=command_name) * (
    env.termination_manager._delay_counters == 0
  )


class Go2WorldModelEnv(AmpWorldModelEnv):
  dof = 12
  frame_dim = 45
  critic_dim = 34 + 3 + 12 + 4

  def _configure_rewards(self, env):
    self.hips = torch.tensor(
      [
        i
        for i, name in enumerate(env.scene["robot"].joint_names)
        if name.endswith("_hip_joint")
      ],
      device=env.device,
    )
    self.target_height = env.cfg.rewards["base_height"].params["target_height"]
    self.max_step_reward = 0.75 * self.representation.dt * 1.5 + 0.25 * 0.1

  def _reset_reward_state(self):
    self.older = self.history[:, -self.frame_dim - self.dof : -self.frame_dim]

  def _reward(self, aux, state, action, recovering, termination_prob):
    w = self.weights
    dt = self.representation.dt
    quat = aux[:, 3:7]
    v = quat_apply_inverse(yaw_quat(quat), quat_apply(quat, state[:, 4:7]))
    yaw_rate = quat_apply(quat, state[:, 7:10])[:, 2]
    lin = (self.command[:, :2] - v[:, :2]).square().sum(1)
    ang = (self.command[:, 2] - yaw_rate).square()
    tracking = w["track_lin_vel_xy_exp"] * torch.exp(
      -lin / self.std["track_lin_vel_xy_exp"] ** 2
    ) + w["track_ang_vel_z_exp"] * torch.exp(
      -ang / self.std["track_ang_vel_z_exp"] ** 2
    )
    q, dq = state[:, 10:].split(12, dim=1)
    contact = self.contact(contact_features(state, self.command, recovering))[
      :, 0
    ].clamp_max(0)
    task = (
      torch.where(
        recovering,
        w["recovery_progress"] * recovery_score(state[:, 0], state[:, 3]),
        tracking,
      )
      + w["base_height"] * (state[:, 0] - self.target_height).square()
      + w["lin_vel_z_l2"] * state[:, 6].square()
      + w["ang_vel_xy_l2"] * state[:, 7:9].square().sum(1)
      + w["flat_orientation_l2"] * state[:, 1:3].square().sum(1)
      + w["dof_acc_l2"] * ((dq - self.state[:, 22:]) / dt).square().sum(1)
      + w["action_rate_l2"] * (action - self.previous).square().sum(1)
      + w["action_smoothness_l2"]
      * (action - 2 * self.previous + self.older).square().sum(1)
      + w["dof_pos_limits"]
      * (q - q.clamp(self.limits[:, 0], self.limits[:, 1])).abs().sum(1)
      + w["joint_deviation_hip"] * (q - self.default_q)[:, self.hips].abs().sum(1)
      + contact
    )
    self.older = self.previous
    # No TO expert performs get-up. Do not score fallen poses as trot.
    mixed = self.style.reward(self.state[:, 10:], state[:, 10:], task * dt)
    return torch.where(recovering, 0.75 * task * dt, mixed)
