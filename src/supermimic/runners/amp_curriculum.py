"""G1 curriculum driven by held-out MuJoCo rollouts, independent of WM reward."""

from dataclasses import dataclass, fields

import torch
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat


@dataclass(frozen=True)
class Stage:
  name: str
  standing: float
  forward: tuple[float, float]
  lateral: float
  yaw: float
  from_motion: float
  recovery: float = 0.0


STAGES = (
  Stage("balance", 0.50, (0.2, 1.0), 0.0, 0.0, 0.25),
  Stage("walk", 0.30, (-0.5, 1.5), 0.25, 0.6, 0.50),
  Stage("run", 0.20, (-0.5, 3.0), 0.35, 1.0, 0.60),
  *(
    Stage(f"recovery_{p}", 0.15, (-1.5, 3.5), 0.5, 1.57, 0.65, p / 100)
    for p in (10, 20, 30, 40)
  ),
)
PROBES = ("stand", "walk", "run")
SPEEDS = (0.0, 0.6, 2.0)
PASS_RATES = (0.80, 0.70, 0.60)


@dataclass
class Curriculum:
  index: int = 0
  streak: int = 0
  recovery_start: int | None = None

  @property
  def stage(self):
    return STAGES[self.index]

  def observe(self, rates, step):
    if self.index == len(STAGES) - 1:
      return False
    required = min(self.index + 1, len(PROBES))
    passed = all(rates[PROBES[i]] >= PASS_RATES[i] for i in range(required))
    self.streak = self.streak + 1 if passed else 0
    if self.streak < 2:
      return False
    self.streak = 0
    self.index += 1
    if self.stage.recovery and self.recovery_start is None:
      self.recovery_start = step
    return True

  def force(self, steps):
    if self.recovery_start is None:
      return 0.0
    return max(0.0, 300.0 - 20.0 * ((steps - self.recovery_start) // 12000))

  def apply(self, env):
    # The loader installs the delayed termination manager at startup. Switch
    # eligibility only on reset so an ongoing attempt retains its timer.
    stage = self.stage
    cmd = env.command_manager.get_term("twist").cfg
    cmd.rel_standing_envs = stage.standing
    cmd.rel_heading_envs = 0.0 if self.index == 0 else 0.25
    cmd.ranges.lin_vel_x = stage.forward
    cmd.ranges.lin_vel_y = (-stage.lateral, stage.lateral)
    cmd.ranges.ang_vel_z = (-stage.yaw, stage.yaw)
    env.amp_stage = stage


def motion_pools(frames):
  """Select upright forward motion in the pelvis heading frame."""
  quat = frames["root_quat"]
  velocity = quat_apply_inverse(yaw_quat(quat), frames["root_lin_vel"])
  forward = velocity[:, 0]
  valid = (
    (frames["root_pos"][:, 2] > 0.6)
    & (velocity[:, 1].abs() < 0.4)
    & (quat[:, 1:3].square().sum(1) < 0.1)
  )
  pools = {}
  for key, low, high in (("walk", 0.35, 1.0), ("run", 1.3, 2.5)):
    keep = valid & (forward >= low) & (forward <= high)
    if not keep.any():
      raise ValueError(f"Missing forward {key} frames in WalkandRun")
    pools[key] = {name: value[keep] for name, value in frames.items()}
  return pools


def motion_timeout(env):
  # Use ordinary timeout semantics so replay never crosses a motion reset.
  return env.episode_length_buf >= env.amp_horizon


def short_rollouts(rank, num_envs):
  # Recovery occupies ranks [0, 40%). Keep the two cohorts disjoint.
  return rank >= num_envs - num_envs // 4


def curriculum_reset(env, env_ids, **kwargs):
  from src.tasks.amp_loco.mdp.events import reset_from_motion_data

  tm = env.termination_manager
  stage = env.amp_stage
  eligible = env.amp_rank[env_ids] < int(env.num_envs * stage.recovery)
  tm._delay_env_mask[env_ids] = eligible
  tm._delay_counters[env_ids] = 0
  short = short_rollouts(env.amp_rank[env_ids], env.num_envs)
  ids = env_ids[short]
  if len(ids):
    # Keep sampling real transitions in motion even when a policy learns
    # to stop. Only reset states are drawn from clips, never actions.
    env.amp_horizon[ids] = torch.randint(48, 81, (len(ids),), device=env.device)
    running = (stage.forward[1] >= 2.5) & (env.amp_rank[ids] % 2 == 0)
    for key, group in (("walk", ids[~running]), ("run", ids[running])):
      if len(group):
        env.amp_motion_manager.reset(env, group, **{**kwargs, "motion_dir": key})
    # Dynamics-derived link data will only be refreshed after reset.
    robot = env.scene["robot"]
    quat = env.sim.data.qpos[ids][:, robot.indexing.free_joint_q_adr[3:7]]
    velocity = env.sim.data.qvel[ids][:, robot.indexing.free_joint_v_adr[:3]]
    env.amp_forward[ids] = quat_apply_inverse(yaw_quat(quat), velocity)[:, 0]
  env_ids = env_ids[~short]
  eligible = eligible[~short]
  motion = eligible | (torch.rand(len(env_ids), device=env.device) < stage.from_motion)
  default_ids = env_ids[~motion]
  if len(default_ids):
    reset_scene_to_default(env, default_ids)
  reset_from_motion_data(env, env_ids[motion], **kwargs)


def init_curriculum(env, env_ids, motion_dir, recovery_dir, max_delay_steps):
  from src.tasks.amp_loco.mdp.events import MotionResetManager, init_motion_loader
  from src.tasks.amp_loco.mdp.terminations import DelayedTerminationManager

  init_motion_loader(env, env_ids, motion_dir, recovery_dir)
  env.amp_motion_manager = MotionResetManager()
  env.amp_motion_manager.walk_run_frames = motion_pools(
    MotionResetManager.get().walk_run_frames[motion_dir]
  )
  env.amp_forward = torch.zeros(env.num_envs, device=env.device)
  env.amp_horizon = torch.full(
    (env.num_envs,), env.max_episode_length, device=env.device, dtype=torch.long
  )
  # Install the timer with no eligible environments, even at startup.
  env.termination_manager = DelayedTerminationManager(
    env.termination_manager,
    torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
    max_delay_steps,
  )


def setup_training(cfg):
  from src.tasks.amp_loco.mdp.command import (
    AmpUniformVelocityCommand,
    AmpUniformVelocityCommandCfg,
  )

  class TrainingCommand(AmpUniformVelocityCommand):
    def _resample_command(self, env_ids):
      super()._resample_command(env_ids)
      speed = self._env.amp_forward[env_ids]
      moving = speed > 0
      self.is_heading_env[env_ids] &= ~moving
      self.is_standing_env[env_ids] &= ~moving
      self.vel_command_b[env_ids[moving]] = 0
      self.vel_command_b[env_ids[moving], 0] = speed[moving]
      self.vel_command_b[env_ids[self.is_standing_env[env_ids]]] = 0

  class TrainingCommandCfg(AmpUniformVelocityCommandCfg):
    def build(self, env):
      return TrainingCommand(self, env)

  twist = cfg.commands["twist"]
  cfg.commands["twist"] = TrainingCommandCfg(
    **{f.name: getattr(twist, f.name) for f in fields(twist) if f.init}
  )
  cfg.terminations["time_out"].func = motion_timeout
  loader = cfg.events["init_motion_loader"]
  loader.func = init_curriculum
  loader.params.pop("delay_reset_env_ratio")
  cfg.events["reset_from_motion"].func = curriculum_reset
  cfg.curriculum.clear()


GO2_PROBES = {
  "stand": (0.0, 0.0, 0.0),
  "walk": (0.6, 0.0, 0.0),
  "forward_max": (2.0, 0.0, 0.0),
  "backward": (-0.6, 0.0, 0.0),
  "left": (0.0, 0.6, 0.0),
  "right": (0.0, -0.6, 0.0),
  "yaw_left": (0.0, 0.0, 1.0),
  "yaw_right": (0.0, 0.0, -1.0),
}


def make_probe_env(device, seed, *, cfg=None):
  from mjlab.envs import ManagerBasedRlEnv
  from src.tasks.amp_loco.mdp.command import (
    AmpUniformVelocityCommand,
    AmpUniformVelocityCommandCfg,
  )

  from supermimic.envs.amp_world_model import make_amp_cfg

  go2 = cfg is not None
  commands = list(GO2_PROBES.values()) if go2 else [(s, 0.0, 0.0) for s in SPEEDS]

  class ProbeCommand(AmpUniformVelocityCommand):
    def _resample_command(self, env_ids):
      targets = self.vel_command_b.new_tensor(commands)
      self.vel_command_b[env_ids] = targets[env_ids % len(commands)]

  class ProbeCfg(AmpUniformVelocityCommandCfg):
    def build(self, env):
      return ProbeCommand(self, env)

  if cfg is None:
    cfg = make_amp_cfg()
  cfg.scene.num_envs = 64 * len(commands)
  cfg.seed = seed
  cfg.curriculum.clear()
  for name in ("push_robot", "recovery_assist_force", "init_motion_loader"):
    cfg.events.pop(name, None)
  cfg.events["reset_from_motion"] = EventTermCfg(
    func=reset_scene_to_default, mode="reset"
  )
  cfg.observations["actor"].enable_corruption = False
  cfg.commands["twist"] = ProbeCfg(
    entity_name="robot",
    resampling_time_range=(10.0, 10.0),
    ranges=ProbeCfg.Ranges(
      lin_vel_x=(0.0, 2.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
    ),
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  env.go2_probe = go2
  return env


@torch.no_grad()
def probe_locomotion(env, actor):
  """Score one 5 s attempt from stand. No exploration, push, pull or retries."""
  actor.eval()
  obs, _ = env.reset()
  data = env.scene["robot"].data
  steps = round(5 / env.step_dt)
  settle = round(1 / env.step_dt)
  error = torch.zeros(env.num_envs, device=env.device)
  go2 = getattr(env, "go2_probe", False)
  min_height = 0.18 if go2 else 0.58
  yaw_error = torch.zeros_like(error)
  valid = torch.ones_like(error, dtype=torch.bool)
  target = env.command_manager.get_command("twist").clone()
  for k in range(steps):
    obs, _, done, truncated, _ = env.step(actor(obs))
    height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    valid &= (
      ~(done | truncated)
      & (height > min_height)
      & (-data.projected_gravity_b[:, 2] > 0.75)
    )
    if k >= settle:
      velocity = data.root_link_lin_vel_b
      if go2:
        error += (velocity[:, :2] - target[:, :2]).norm(dim=1)
        yaw_error += (data.root_link_ang_vel_w[:, 2] - target[:, 2]).abs()
      else:
        error += (
          (velocity[:, 0] - target[:, 0]).square() + velocity[:, 1].square()
        ).sqrt()
  if go2:
    xy_tol = error.new_tensor([0.2, 0.35, 0.7, 0.35, 0.35, 0.35, 0.3, 0.3])
    valid &= yaw_error / (steps - settle) < 0.5
    passed = valid.view(-1, len(GO2_PROBES)) & (
      (error / (steps - settle)).view(-1, len(GO2_PROBES)) < xy_tol
    )
    return dict(zip(GO2_PROBES, passed.float().mean(0).tolist(), strict=True))
  mean_error = (error / (steps - settle)).view(-1, len(SPEEDS))
  passed = valid.view_as(mean_error) & (
    mean_error < error.new_tensor([0.20, 0.35, 0.70])
  )
  return dict(zip(PROBES, passed.float().mean(0).tolist(), strict=True))
