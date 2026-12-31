"""Play a local G1 SuperMimic AMP policy in MuJoCo."""

import argparse
import os
import sys
import threading
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--checkpoint", type=Path, default=PROJECT / "logs/amp_g1_motion/latest.pt"
  )
  parser.add_argument(
    "--amp-root",
    default=os.environ.get("AMP_MJLAB_ROOT", "~/lab/CodeGeeXProjects/AMP_mjlab"),
  )
  parser.add_argument("--mode", choices=("walk", "recovery"), default="walk")
  parser.add_argument("--viewer", choices=("native", "viser"), default="native")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--steps", type=int, help="Exit after this many control steps")
  parser.add_argument("--vx", type=float, help="Forward m/s (walk 0.6, recovery 0)")
  parser.add_argument("--vy", type=float, default=0.0, help="Left m/s")
  parser.add_argument("--yaw-rate", type=float, default=0.0, help="Yaw rad/s")
  parser.add_argument(
    "--assist",
    action="store_true",
    help="Demonstrate the 300 N pull after 125 fallen steps",
  )
  args = parser.parse_args()
  if args.assist and args.mode != "recovery":
    parser.error("--assist requires --mode recovery")
  if args.vx is None:
    args.vx = 0.6 if args.mode == "walk" else 0.0
  if args.steps is not None and args.steps < 1:
    parser.error("--steps must be positive")
  args.amp_root = Path(args.amp_root).expanduser().resolve()
  if not (args.amp_root / "src/tasks/amp_loco").is_dir():
    parser.error(f"Check --amp-root: {args.amp_root}")
  args.checkpoint = args.checkpoint.expanduser()
  if not args.checkpoint.is_file():
    parser.error(f"Check --checkpoint: {args.checkpoint}")
  return args


def configure(args):
  from mjlab.envs.mdp.events import reset_scene_to_default
  from mjlab.managers.event_manager import EventTermCfg
  from src.tasks.amp_loco.mdp.command import (
    AmpUniformVelocityCommand,
    AmpUniformVelocityCommandCfg,
  )

  from supermimic.envs.amp_world_model import make_amp_cfg

  class PlayCommand(AmpUniformVelocityCommand):
    # Keep the original slider ranges so Viser can override the CLI command.
    def _resample_command(self, env_ids):
      self.vel_command_b[env_ids, 0] = args.vx
      self.vel_command_b[env_ids, 1] = args.vy
      self.vel_command_b[env_ids, 2] = args.yaw_rate

  class PlayCommandCfg(AmpUniformVelocityCommandCfg):
    def build(self, env):
      return PlayCommand(self, env)

  cfg = make_amp_cfg()
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  cfg.curriculum.clear()
  cfg.events.pop("push_robot", None)
  cfg.observations["actor"].enable_corruption = False
  cfg.commands["twist"] = PlayCommandCfg(
    entity_name="robot",
    resampling_time_range=(1e6, 1e6),
    heading_command=False,
    debug_vis=True,
    ranges=PlayCommandCfg.Ranges(
      lin_vel_x=(-1.5, 3.5),
      lin_vel_y=(-0.5, 0.5),
      ang_vel_z=(-1.57, 1.57),
      heading=None,
    ),
  )
  if args.mode == "walk":
    cfg.events.pop("init_motion_loader")
    cfg.events["reset_from_motion"] = EventTermCfg(
      func=reset_scene_to_default, mode="reset"
    )
  else:
    cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 1.0
    cfg.events["reset_from_motion"].params["force_recovery"] = True
  if args.assist:
    cfg.events["recovery_assist_force"].params["apply_prob"] = 1.0
  else:
    cfg.events.pop("recovery_assist_force")
  return cfg


def fallen_resets(cfg):
  """The Recovery clip also contains upright walking. Sample fallen frames only."""
  from src.tasks.amp_loco.mdp.events import MotionResetManager

  directory = cfg.events["reset_from_motion"].params["recovery_dir"]
  pools = MotionResetManager.get().recovery_frames
  frames = pools[directory]
  # WXYZ quaternion, world vertical component of pelvis up.
  up = 1 - 2 * frames["root_quat"][:, 1:3].square().sum(1)
  mask = (frames["root_pos"][:, 2] < 0.4) & (up < 0.5)
  if not mask.any():
    raise ValueError(f"No fallen poses in {directory}")
  pools[directory] = {key: value[mask] for key, value in frames.items()}


def main():
  args = parse_args()
  sys.path[:0] = [str(args.amp_root), str(PROJECT / "src")]
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

  from supermimic.envs.amp_world_model import AmpActor

  class PlayEnv(RslRlVecEnvWrapper):
    def reset(self):
      # Manual resets must also restart the delayed termination timer.
      if args.mode == "recovery":
        self.unwrapped.termination_manager._delay_counters.zero_()
      return super().reset()

  saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  actor = AmpActor()
  actor.load_state_dict(saved["actor"])
  actor.to(args.device).eval()
  print(
    f"Loaded {args.checkpoint} at step {saved['steps']}. Mode {args.mode}, assist={args.assist}"
  )
  del saved
  cfg = configure(args)
  sim = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    if args.mode == "recovery":
      fallen_resets(cfg)
    env = PlayEnv(sim)
    if env.get_observations()["actor"].shape != (1, 384):
      raise ValueError("Expected four 96-wide AMP frames")
    print(
      f"Initial height {sim.scene['robot'].data.root_link_pos_w[0, 2].item():.3f} m, command {sim.command_manager.get_command('twist')[0].tolist()}"
    )
    if args.viewer == "native":
      viewer = NativeMujocoViewer(env, actor)
      print("Enter resets, Space pauses, +/- change speed, Right steps while paused.")
      # launch_passive spawns a daemon renderer. Handle.close() only requests
      # exit. Wait for teardown before GLFW and the simulator are released.
      existing = set(threading.enumerate())
      try:
        viewer.run(num_steps=args.steps)
      finally:
        for thread in set(threading.enumerate()) - existing:
          if "_launch_internal" in thread.name:
            thread.join(timeout=5)
    else:
      import viser

      server = viser.ViserServer(host="127.0.0.1", label="SuperMimic G1")
      try:
        viewer = ViserPlayViewer(env, actor, viser_server=server)
        viewer.run(num_steps=args.steps)
      finally:
        server.stop()
    status = viewer.get_status()
    if status.last_error:
      raise RuntimeError(status.last_error)
    print(f"Played {status.step_count} steps.")
  finally:
    sim.close()


if __name__ == "__main__":
  main()
