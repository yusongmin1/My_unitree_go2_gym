"""G1 AMP task in SuperMimic's differentiable generalized coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul, yaw_quat
from tensordict import TensorDict
from torch import nn

from supermimic.sim_context import SimContext


@dataclass(frozen=True)
class Recovery:
  trigger: int
  duration: int
  probability: float
  timeout: int
  min_height: float
  min_up: float

  @classmethod
  def from_env(cls, env):
    params = env.cfg.events["recovery_assist_force"].params
    terms = env.cfg.terminations
    return cls(
      params["trigger_delay_steps"],
      params["duration_steps"],
      params["apply_prob"],
      env.termination_manager._max_delay_steps,
      terms["bad_base_height"].params["minimum_height"],
      math.cos(terms["bad_orientation"].params["limit_angle"]),
    )

  def advance(self, count, remaining, eligible, fallen, draw):
    # An event generated after step t affects physics starting at t+1.
    count = torch.where(eligible & fallen, count + 1, 0)
    terminal = fallen & (~eligible | (count >= self.timeout))
    count = torch.where(terminal, 0, count)
    start = (count == self.trigger) & (draw < self.probability)
    remaining = torch.where(start, self.duration, (remaining - 1).clamp_min(0))
    return count, torch.where(count > 0, remaining, 0), terminal


def static_context(env, torso_name="torso_link"):
  """Read actual startup randomizations, including the wrapped motor tensors."""
  robot = env.scene["robot"]
  base = SimContext.from_env(env)
  context = base.read(env)
  # body_ipos is an absolute position, while the event ranges describe offsets.
  com = base.find("base_com")
  torso = int(robot.indexing.body_ids[robot.body_names.index(torso_name)])
  nominal = torch.as_tensor(env.sim.mj_model.body_ipos[torso], device=env.device)
  context[:, com] -= nominal / base.scale[com]
  if torso_name == "trunk":
    return context * 0.1
  masses = env.sim.model.body_mass[:, robot.indexing.body_ids.long()]
  relative_mass = masses / masses.mean(0).clamp_min(1e-6) - 1
  scales = []
  for wrapper in robot.actuators:
    motor = wrapper.base_actuator
    scales.extend(
      [
        motor.stiffness / motor.default_stiffness - 1,
        motor.damping / motor.default_damping - 1,
        motor._effort_y1 / motor.default_effort_y1 - 1,
      ]
    )
  return torch.cat([context * 0.1, relative_mass, *scales], dim=-1)


def transition_context(static, previous, force_n):
  # Delay is 0..3 physics substeps, shorter than one control step. Condition
  # on the previous target and learn the average over stochastic substep lags.
  return torch.cat((static, previous, force_n[:, None] / 300.0), dim=-1)


def full_state(env):
  data = env.scene["robot"].data
  return torch.cat(
    [
      data.root_link_pos_w - env.scene.env_origins,
      data.root_link_quat_w,
      data.joint_pos,
      data.root_link_lin_vel_w,
      data.root_link_ang_vel_w,
      data.joint_vel,
    ],
    dim=-1,
  )


class AmpActor(nn.Module):
  """Four AMP frames in, one direct normalized joint-position command out."""

  def __init__(self, dof=29):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(4 * (9 + 3 * dof), 512),
      nn.ELU(),
      nn.Linear(512, 256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.ELU(),
      nn.Linear(128, dof),
    )
    self.register_buffer(
      "scale",
      torch.tensor(
        [0.5] * 3 + [1.0] * 6 + [1.0] * dof + [0.1] * dof + [1.0] * dof
      ).repeat(4),
    )

  def forward(self, obs):
    return self.net(obs["actor"] * self.scale).clamp(-6, 6)


# Signals requiring contact sensors or event memory are supervised from mjlab.
CONTACT_TERMS = (
  "foot_slip",
  "feet_orientation_l2",
  "feet_too_near",
  "self_collisions",
  "prone_hand_recovery",
)


def contact_features(state, command, recovering):
  split = (state.shape[1] + 10) // 2
  return torch.cat(
    [
      state[:, :10],
      state[:, 10:split],
      state[:, split:] * 0.1,
      command,
      recovering[:, None].float(),
    ],
    -1,
  )


def make_amp_cfg():
  """Use the same tracking kernel for collection, evaluation and playback."""
  from src.tasks.amp_loco.config.g1.env_cfgs import g1_amp_flat_env_cfg

  cfg = g1_amp_flat_env_cfg(play=False, enable_actuator_delay=True)
  cfg.rewards["track_anchor_linear_velocity"].params["std"] = 0.5
  return cfg


def torso(aux, state, offset):
  """G1 pelvis -> yaw -> roll -> pitch kinematics, including waist rates."""
  angles = state[:, 22:25] * 0.5
  rates = state[:, 51:54]
  root = aux[:, 3:7]
  angular = quat_apply(root, state[:, 7:10])
  quat = root
  for i, axis in enumerate((2, 0, 1)):
    unit = torch.zeros_like(rates)
    unit[:, axis] = 1
    angle = angles[:, i : i + 1]
    angular = angular + quat_apply(quat, unit * rates[:, i : i + 1])
    quat = quat_mul(quat, torch.cat([angle.cos(), unit * angle.sin()], -1))
    if i == 0:
      arm = quat_apply(quat, offset.expand_as(rates))
      pos = aux[:, :3] + arm
      linear = quat_apply(root, state[:, 4:7]) + torch.linalg.cross(angular, arm)
  return pos, quat, linear, angular


class AmpWorldModelEnv:
  """BPTT adapter. Only the dynamics sees the physical context and applied force."""

  dof = 29
  frame_dim = 96
  critic_dim = 68 + 3 + 29 + 4

  def __init__(self, env, dynamics, representation, style, contact):
    self.dynamics = dynamics
    self.representation = representation
    self.style = style
    self.contact = contact
    self.recovery = Recovery.from_env(env)
    data = env.scene["robot"].data
    self.limits = data.soft_joint_pos_limits[0]
    self.default_q = data.default_joint_pos[0]
    self.height = data.default_root_state[0, 2]
    self.offset = self.default_q.new_tensor([-0.0039635, 0, 0.044])
    self.down = self.default_q.new_tensor([0, 0, -1])
    self.noise = self.default_q.new_tensor(
      [0.2] * 3
      + [0.05] * 3
      + [0.0] * 3
      + [0.01] * self.dof
      + [0.5] * self.dof
      + [0.0] * self.dof
    )
    self.weights = {k: v.weight for k, v in env.cfg.rewards.items()}
    self.std = {
      k: v.params["std"] for k, v in env.cfg.rewards.items() if "std" in v.params
    }
    self._configure_rewards(env)

  def _configure_rewards(self, env):
    self.hips = torch.tensor([1, 2, 7, 8], device=env.device)
    self.height_ratio = env.cfg.rewards["track_root_height"].params[
      "delay_env_rew_ratio"
    ]
    # Upper bound for the mixed reward, including the capped hand bonus.
    self.max_step_reward = (
      0.75 * self.representation.dt * (max(2.5, self.height_ratio) + 2) + 0.25 * 0.1
    )

  def _obs(self):
    timers = torch.stack(
      [
        self.eligible.float(),
        self.count / self.recovery.timeout,
        self.remaining / self.recovery.duration,
        self.magnitude / 300.0,
      ],
      dim=1,
    )
    critic = torch.cat(
      [
        self.state[:, : 10 + self.dof],
        self.state[:, 10 + self.dof :] * 0.1,
        self.command,
        self.previous,
        timers,
      ],
      dim=1,
    )
    return TensorDict(
      {"actor": self.history, "critic": critic},
      batch_size=[len(self.state)],
      device=self.state.device,
    )

  def reset(self, start):
    self.history = start["history"]
    self.command = self.history[:, -self.frame_dim + 6 : -self.frame_dim + 9]
    self.previous = self.history[:, -self.dof :]
    self.state = self.representation.represent(start["state"])
    self.aux = self.representation.extract_aux_state(start["state"])
    self.static = start["static"]
    self.eligible = start["eligible"]
    self.count = start["count"]
    self.remaining = start["remaining"]
    self.magnitude = start["magnitude"]
    self._reset_reward_state()
    return self._obs()

  def _reset_reward_state(self):
    self.pos = torso(self.aux, self.state, self.offset)[0]

  def step(self, action):
    force = self.magnitude * (self.remaining > 0)
    ctx = transition_context(self.static, self.previous, force)
    aux, state = self.dynamics(self.state, action, self.aux, ctx)
    # Keep exact event boundaries for the timer, but give BPTT a gradient
    # near termination, as in SuperMimic's motion-tracking environment.
    margin = torch.maximum(
      (self.recovery.min_height - state[:, 0]) / 0.025,
      (self.recovery.min_up + state[:, 3]) / 0.05,
    )
    fallen = margin > 0
    can_end = ~self.eligible | (self.count + 1 >= self.recovery.timeout)
    termination_prob = torch.sigmoid(margin) * can_end
    self.count, self.remaining, _ = self.recovery.advance(
      self.count, self.remaining, self.eligible, fallen, torch.rand_like(force)
    )
    recovering = self.count > 0
    reward = self._reward(aux, state, action, recovering, termination_prob)
    cmd = self.command
    q, vel = state[:, 10:].split(self.dof, dim=1)
    frame = torch.cat(
      [state[:, 7:10], state[:, 1:4], cmd, q - self.default_q, vel, action], -1
    )
    frame = frame + (torch.rand_like(frame) * 2 - 1) * self.noise
    self.history = torch.cat([self.history[:, self.frame_dim :], frame], -1)
    self.aux, self.state, self.previous = aux, state, action
    return self._obs(), reward, termination_prob

  def _reward(self, aux, state, action, recovering, termination_prob):
    pos, quat, linear, angular = torso(aux, state, self.offset)
    cmd = self.command
    target = quat_apply(
      yaw_quat(quat), torch.cat([cmd[:, :2], torch.zeros_like(cmd[:, 2:])], 1)
    )
    ang_error = (angular[:, 2] - cmd[:, 2]).square()
    ang_error = ang_error + quat_apply_inverse(quat, angular)[:, :2].square().sum(1)
    gravity = quat_apply_inverse(quat, self.down.expand_as(linear))
    w = self.weights

    def track(name, error):
      return w[name] * torch.exp(-error / self.std[name] ** 2)

    q = state[:, 10:39]
    vel = state[:, 39:]
    walk = (
      track("track_anchor_linear_velocity", (linear - target).square().sum(1))
      + track("track_anchor_angular_velocity", ang_error)
      + track("body_ang_vel_xy_l2", state[:, 7:9].square().sum(1))
      + w["body_orientation_l2"] * gravity[:, :2].square().sum(1)
      + w["flat_orientation_l2"] * state[:, 1:3].square().sum(1)
      + w["joint_deviation_hip"] * (q - self.default_q)[:, self.hips].abs().sum(1)
    )
    recovery_reward = self.height_ratio * track(
      "track_root_height", (self.height - state[:, 0]).square()
    ) + w["penalty_xy_rate_before_stand"] * (pos - self.pos)[:, :2].norm(dim=1)
    dt = self.representation.dt
    violation = (q - q.clamp(self.limits[:, 0], self.limits[:, 1])).abs().sum(1)
    estimates = self.contact(contact_features(state, cmd, recovering))
    # The first four terms are costs. Bound the sparse hand bonus to avoid
    # rewarding extrapolation beyond the simulated data.
    contacts = estimates[:, :4].clamp_max(0).sum(1) + estimates[:, 4].clamp(0, 2)
    task = (
      torch.where(recovering, recovery_reward, walk)
      + contacts
      + w["joint_pos_limits"] * violation
      + w["action_rate_l2"] * (action - self.previous).square().sum(1)
      + w["joint_acc_l2"] * ((vel - self.state[:, 39:]) / dt).square().sum(1)
      + w["is_terminated"] * termination_prob
    )
    self.pos = pos
    return self.style.reward(self.state[:, 10:], state[:, 10:], task * dt)
