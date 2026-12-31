"""AMP motion prior and G1/Go2 collection for the SuperMimic WM/BPTT learners."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from rsl_rl.modules import Discriminator
from tensordict import TensorDict
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from supermimic.envs.amp_world_model import (
  CONTACT_TERMS,
  AmpActor,
  AmpWorldModelEnv,
  contact_features,
  full_state,
  static_context,
  transition_context,
)
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  PolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import create_representation
from supermimic.runners.amp_curriculum import Curriculum, probe_locomotion
from supermimic.utils.helpers import extract_action_scale_offset


def expert_pairs(directory, dt, device):
  """Do not join the last frame of one motion to the first of another."""
  pairs = []
  for path in sorted(Path(directory).glob("*.npz")):
    with np.load(path) as clip:
      if not np.isclose(clip["fps"].item() * dt, 1.0):
        raise ValueError(f"{path} must be resampled to {1 / dt:g} Hz")
      frame = torch.as_tensor(
        np.hstack([clip["joint_pos"], clip["joint_vel"]]),
        dtype=torch.float32,
        device=device,
      )
      if frame.shape[1] != 58 or len(frame) < 2:
        raise ValueError(f"Invalid G1 clip {path}")
      pairs.append(torch.cat([frame[:-1], frame[1:]], 1))
  if not pairs:
    raise ValueError(f"No expert clips in {directory}")
  return torch.cat(pairs)


class Style(nn.Module):
  def __init__(self, env):
    super().__init__()
    self.bank = getattr(env, "bank", None)
    if self.bank is None:
      paths = env.cfg.events["init_motion_loader"].params
      walk, recovery = [
        expert_pairs(paths[key], env.step_dt, env.device)
        for key in ("motion_dir", "recovery_dir")
      ]
      states = torch.cat([walk, recovery]).reshape(-1, 58)
    else:
      states = self.bank.frames[:, 13:]
    std, mean = torch.std_mean(states, dim=0)
    self.register_buffer("mean", mean.repeat(2))
    self.register_buffer("std", std.clamp_min(0.1).repeat(2))
    if self.bank is None:
      self.walk = self.normalize(walk)
      self.recovery = self.normalize(recovery)
    self.disc = Discriminator(
      2 * states.shape[1], 0.1, [1024, 512, 256], env.device, task_reward_lerp=0.75
    )

  def normalize(self, pair):
    return ((pair - self.mean) / self.std).clamp(-5, 5)

  def loss(self, pair, recovery_fraction):
    n = round(len(pair) * recovery_fraction)

    def sample(pool, size):
      return pool[torch.randint(len(pool), (size,), device=pair.device)]

    if self.bank is not None:
      expert = self.normalize(self.bank.expert(len(pair)))
    else:
      expert = torch.cat([sample(self.walk, len(pair) - n), sample(self.recovery, n)])
    penalty = self.disc.compute_grad_pen(*expert.chunk(2, 1), lambda_=10)
    return (
      0.5
      * (
        (self.disc(expert) - 1).square().mean()
        + (self.disc(self.normalize(pair)) + 1).square().mean()
      )
      + penalty
    )

  def reward(self, joints, next_joints, task):
    # AMP_mjlab's predict_amp_reward runs under no_grad. Keep its formula
    # differentiable w.r.t. predicted states with discriminator weights frozen.
    score = self.disc(self.normalize(torch.cat([joints, next_joints], 1))).squeeze(1)
    style = self.disc.amp_reward_coef * (1 - 0.25 * (score - 1).square()).clamp_min(0)
    return torch.lerp(style, task, self.disc.task_reward_lerp)


class AmpRunner:
  def __init__(self, env, args, log_dir, probe):
    self.env = env
    self.probe = probe
    self.args = args
    self.log_dir = log_dir
    self.writer = SummaryWriter(str(log_dir), flush_secs=10)
    device = env.device
    self.go2 = args.task == "go2"
    if self.go2:
      from supermimic.envs.go2_amp import Go2Curriculum, Go2WorldModelEnv

      curriculum_cls, world_cls = Go2Curriculum, Go2WorldModelEnv
      body, contacts = "trunk", ("self_collisions",)
    else:
      curriculum_cls, world_cls = Curriculum, AmpWorldModelEnv
      body, contacts = "torso_link", CONTACT_TERMS
      env.amp_rank = torch.randperm(env.num_envs, device=device)
    self.curriculum = curriculum_cls()
    self.dof = dof = world_cls.dof
    self.frame_dim = world_cls.frame_dim
    state_dim = 13 + 2 * dof
    robot = env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")
    self.static = static_context(env, body)
    self.torso_id = int(robot.indexing.body_ids[robot.body_names.index(body)])
    self.assist = env.event_manager.get_term_cfg("recovery_assist_force").func
    self.had_pull = torch.zeros(env.num_envs, device=device, dtype=torch.bool)
    self.contact_ids = [env.reward_manager.active_terms.index(k) for k in contacts]
    self.actor = AmpActor(dof).to(device)
    self.style = Style(env)
    self.contact = nn.Sequential(
      nn.Linear(14 + 2 * dof, 256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.ELU(),
      nn.Linear(128, len(contacts)),
    ).to(device)
    self.aux_opt = torch.optim.Adam(
      [*self.style.parameters(), *self.contact.parameters()], lr=2e-4
    )
    self.rep = create_representation(
      "gencoord",
      state_dim,
      dof,
      env.step_dt,
      env.cfg.decimation,
      robot.data.default_joint_pos[0],
      "proprio",
      supervise_root_velocity=True,
    )
    context_dim = self.static.shape[1] + dof + 1
    self.dynamics = Dynamics(
      self.rep,
      dof,
      context_dim,
      *extract_action_scale_offset(env),
      hidden_dims=(1024, 1024, 1024),
    ).to(device)
    self.wm = WorldModelLearner(
      self.dynamics,
      self.rep,
      WorldModelLearnerCfg(
        batch_size=args.batch_size, num_batches=args.wm_batches, horizon=args.wm_horizon
      ),
      device,
    )
    self.imagined = world_cls(env, self.dynamics, self.rep, self.style, self.contact)
    self.critic = build_mlp(self.imagined.critic_dim, (256, 128), 1).to(device)
    self.policy = ActorCriticPolicyLearner(
      self.actor,
      self.critic,
      self.imagined,
      PolicyLearnerCfg(lr=1e-4, horizon=args.horizon, batch_size=args.batch_size),
      device,
    )
    schema = {
      k: FieldSpec(d)
      for k, d in {
        "state": state_dim,
        "action": dof,
        "sim_ctx": context_dim,
        "frame": self.frame_dim,
        "contact": len(contacts),
      }.items()
    }
    schema.update(
      {
        key: FieldSpec(dtype=torch.bool)
        for key in ("terminated", "truncated", "eligible")
      }
    )
    schema.update({key: FieldSpec(dtype=torch.long) for key in ("count", "remaining")})
    self.buffer = ReplayBuffer(schema, args.buffer_size, env.num_envs, device)
    self.steps = 0
    self.updates = 0
    self.modules = dict(
      actor=self.actor,
      critic=self.critic,
      dynamics=self.dynamics,
      style=self.style,
      contact=self.contact,
    )
    self.optimizers = [
      *self.wm.optimizers,
      *self.policy.actor_optimizers,
      *self.policy.critic_optimizers,
      self.aux_opt,
    ]
    if args.resume:
      saved = torch.load(args.resume, weights_only=True, map_location=device)
      if "curriculum" not in saved or "critic" not in saved:
        raise ValueError("Resume requires a curriculum checkpoint with critic weights")
      self.curriculum = curriculum_cls(**saved["curriculum"])
      for key, module in self.modules.items():
        module.load_state_dict(saved[key])
      for optimizer, state in zip(self.optimizers, saved["optimizers"], strict=True):
        optimizer.load_state_dict(state)
      self.steps = env.common_step_counter = saved["steps"]
      self.updates = saved["updates"]
    if self.go2 and args.recovery_fraction is not None:
      self.curriculum.index = round(10 * args.recovery_fraction)
      if self.curriculum.index and self.curriculum.recovery_start is None:
        self.curriculum.recovery_start = self.steps
    self.curriculum.apply(env)
    self.assist.current_force = self.curriculum.force(self.steps)
    self.obs, _ = env.reset()
    if (
      tuple(action.target_names) != tuple(robot.joint_names)
      or self.obs["actor"].shape[1] != 4 * self.frame_dim
    ):
      raise ValueError("Unexpected AMP action order or observation width")
    print(
      f"WM + BPTT + critic | steps={self.steps} | PD {dof} | context={context_dim} | push disabled | {self.curriculum.stage}",
      flush=True,
    )

  @torch.no_grad()
  def collect(self, n):
    env = self.env
    tm = env.termination_manager
    self.actor.eval()
    states, actions, stats = [], [], []
    for _ in range(n):
      state = full_state(env)
      frame = self.obs["actor"][:, -self.frame_dim :].clone()
      count = tm._delay_counters.clone()
      eligible = tm._delay_env_mask.clone()
      remaining = self.assist._remaining.clone()
      # mjlab writes the next step's force AFTER integration, so read it now.
      force = env.sim.data.xfrc_applied[:, self.torso_id, 2].clone()
      context = transition_context(self.static, frame[:, -self.dof :], force)
      sigma = max(0.08, 0.2 - 0.12 * self.steps / 120000)
      self.assist.current_force = self.curriculum.force(self.steps + 1)
      action = (
        self.actor(self.obs) + sigma * torch.randn_like(frame[:, -self.dof :])
      ).clamp(-6, 6)
      self.obs, reward, done, timeout, _ = env.step(action)
      # DelayedTerminationManager otherwise carries a stale count over timeouts.
      tm._delay_counters.masked_fill_(timeout, 0)
      self.had_pull |= force > 0
      exited = (count > 0) & (tm._delay_counters == 0) & ~done & ~timeout
      unaided = exited & ~self.had_pull
      self.had_pull &= tm._delay_counters > 0
      td = TensorDict(
        dict(
          state=state,
          action=action,
          sim_ctx=context,
          frame=frame,
          count=count,
          remaining=remaining,
          eligible=eligible,
          contact=env.reward_manager._step_reward[:, self.contact_ids],
          terminated=done,
          truncated=timeout,
        ),
        batch_size=[env.num_envs],
      )
      self.buffer.insert(td)
      states.append(state)
      actions.append(action)
      stats.append(
        torch.stack(
          [
            reward.mean(),
            done.float().mean(),
            (count > 0).float().mean(),
            (force > 0).float().mean(),
            force.max(),
            action.square().mean(),
            exited.float().mean(),
            unaided.float().mean(),
            eligible.float().mean(),
            (frame[:, 6:9].abs().amax(1) < 0.05).float().mean(),
            (env.scene["robot"].data.root_link_lin_vel_b[:, 0] > 0.3).float().mean(),
            ((env.scene["feet_ground_contact"].data.found > 0).sum(1) == 1)
            .float()
            .mean(),
          ]
        )
      )
      self.steps += 1
    self.wm.update_normalization(torch.cat(states), torch.cat(actions))
    values = torch.stack(stats)
    result = dict(
      zip(
        (
          "sim/reward",
          "sim/terminated",
          "sim/recovering",
          "sim/assisted",
          "sim/force_N",
          "sim/action_mse",
          "sim/recovery_exit",
          "sim/unaided_exit",
          "sim/recovery_fraction",
          "sim/stand_command",
          "sim/forward_fraction",
          "sim/single_support",
        ),
        values.mean(0),
        strict=True,
      )
    )
    result["sim/force_N"] = values[:, 4].max()
    result["sim/sigma"] = sigma
    return result

  def update_aux(self, batch):
    self.style.requires_grad_(True)
    self.contact.requires_grad_(True)
    state = self.rep.represent(batch["state"][:, :2])
    loss = self.style.loss(state[:, :, 10:].flatten(1), self.curriculum.stage.recovery)
    x = contact_features(
      state[:, 1], batch["frame"][:, 0, 6:9], batch["count"][:, 1] > 0
    )
    contact_loss = nn.functional.smooth_l1_loss(self.contact(x), batch["contact"][:, 0])
    self.aux_opt.zero_grad(set_to_none=True)
    (loss + contact_loss).backward()
    self.aux_opt.step()
    self.style.requires_grad_(False)
    self.contact.requires_grad_(False)
    return {"Loss/disc": loss.detach(), "Loss/contact": contact_loss.detach()}

  def start(self):
    history, _ = self.buffer.sample_causal(4, self.args.batch_size)
    current = history[:, -1]
    return TensorDict(
      dict(
        history=history["frame"].flatten(1),
        state=current["state"],
        static=current["sim_ctx"][:, : -self.dof - 1],
        eligible=current["eligible"],
        count=current["count"],
        remaining=current["remaining"],
        magnitude=current["state"].new_full((len(current),), self.assist.current_force),
      ),
      batch_size=[len(current)],
      device=self.env.device,
    )

  def save(self, name):
    tmp = self.log_dir / (name + ".tmp")
    torch.save(
      {
        **{key: m.state_dict() for key, m in self.modules.items()},
        "optimizers": [opt.state_dict() for opt in self.optimizers],
        "steps": self.steps,
        "updates": self.updates,
        "curriculum": asdict(self.curriculum),
        "args": vars(self.args),
      },
      tmp,
    )
    tmp.replace(self.log_dir / name)

  def run(self):
    args = self.args
    start_time = time.monotonic()
    initial = self.steps
    next_probe = (initial // args.probe_interval + 1) * args.probe_interval
    if args.steps <= initial + max(args.wm_horizon + 1, args.collect) or (
      args.steps - initial < args.warmup
    ):
      raise ValueError(
        "Need enough remaining steps to refill replay and train the actor"
      )
    metrics = self.collect(max(args.wm_horizon + 1, args.collect))
    first_policy = True
    while self.steps < args.steps:
      metrics.update(self.collect(min(args.collect, args.steps - self.steps)))
      batches = self.buffer.sample(
        args.wm_horizon + 1, args.wm_batches * args.batch_size
      )
      metrics.update(self.wm.update(batches.split(args.batch_size)))
      metrics["wm/assisted_fraction"] = (
        (batches["sim_ctx"][:, :-1, -1] > 0).float().mean()
      )
      vx = self.rep.represent(batches["state"])[:, :, 4].mean(1)
      metrics["wm/forward_windows"] = (vx > 0.3).float().mean()
      metrics.update(self.update_aux(batches[: args.batch_size]))
      training = self.buffer.num_transitions >= args.warmup
      if training:
        metrics.update(self.policy.update([self.start()]))
      self.updates += 1
      values = {k: float(v) for k, v in metrics.items()}
      if not all(math.isfinite(v) for v in values.values()):
        raise FloatingPointError(values)
      checked = training and self.steps >= next_probe
      if checked:
        rates = probe_locomotion(self.probe, self.actor)
        for name, rate in rates.items():
          self.writer.add_scalar("probe/" + name, rate, self.steps)
        if not (
          self.go2 and args.recovery_fraction is not None
        ) and self.curriculum.observe(rates, self.steps):
          self.curriculum.apply(self.env)
          self.assist.current_force = self.curriculum.force(self.steps)
          self.save(f"start_{self.curriculum.stage.name}.pt")
        print(
          json.dumps(
            dict(
              steps=self.steps,
              probe=rates,
              stage=self.curriculum.stage.name,
              streak=self.curriculum.streak,
            )
          ),
          flush=True,
        )
        next_probe += args.probe_interval
      if self.updates <= 5 or self.updates % 10 == 0 or (training and first_policy):
        values["sim/fps"] = (
          (self.steps - initial) * self.env.num_envs / (time.monotonic() - start_time)
        )
        values["sim/curriculum_N"] = self.assist.current_force
        values["curriculum/stage"] = self.curriculum.index
        values["curriculum/target_recovery"] = self.curriculum.stage.recovery
        for k, v in values.items():
          self.writer.add_scalar(k, v, self.steps)
        print(
          json.dumps(
            dict(
              steps=self.steps,
              updates=self.updates,
              **{k: round(v, 6) for k, v in values.items()},
            )
          ),
          flush=True,
        )
      if training and (first_policy or checked or self.updates % 250 == 0):
        self.save("latest.pt")
        first_policy = False
      if self.updates % 5000 == 0:
        self.save(f"step_{self.steps}.pt")
    self.save("latest.pt")
    self.writer.close()


@torch.no_grad()
def evaluate_recovery(env, path):
  """One attempt per initially fallen env. Never score post-reset states."""
  saved = torch.load(path, map_location=env.device, weights_only=True)
  go2 = hasattr(env, "bank")
  actor = AmpActor(12 if go2 else 29).to(env.device).eval()
  actor.load_state_dict(saved["actor"])
  obs, _ = env.reset()
  data = env.scene["robot"].data
  ground = env.scene.env_origins[:, 2]
  fallen = (data.root_link_pos_w[:, 2] - ground < (0.28 if go2 else 0.4)) & (
    data.projected_gravity_b[:, 2] > -0.5
  )
  active = fallen.clone()
  success = torch.zeros_like(active)
  held = torch.zeros_like(active, dtype=torch.long)
  for _ in range(env.termination_manager._max_delay_steps):
    obs, _, done, timeout, _ = env.step(actor(obs))
    active &= ~(done | timeout)
    standing = (
      active
      & (data.root_link_pos_w[:, 2] - ground > (0.22 if go2 else 0.64))
      & (data.projected_gravity_b[:, 2] < -0.9)
      & (data.root_link_lin_vel_w[:, 2].abs() < 0.5)
      & (env.scene["feet_ground_contact"].data.found > 0).any(dim=1)
    )
    held = torch.where(standing, held + 1, 0)
    success |= held >= round(0.5 / env.step_dt)
  n = int(fallen.sum())
  return {
    "checkpoint_steps": saved["steps"],
    "attempts": n,
    "stood": int(success.sum()),
    "unaided_success_rate": float(success.sum()) / n if n else None,
  }
