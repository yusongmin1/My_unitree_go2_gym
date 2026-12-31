"""Launch the flat G1 or Go2 AMP environment with SuperMimic dynamics and BPTT."""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--amp-root",
    default=os.environ.get("AMP_MJLAB_ROOT", "~/lab/CodeGeeXProjects/AMP_mjlab"),
  )
  parser.add_argument("--task", choices=("g1", "go2"), default="g1")
  parser.add_argument("--to-dir", default=os.getenv("GO2_TO_DATASETS", "~/TO/datasets"))
  parser.add_argument(
    "--recovery-fraction",
    type=float,
    choices=[0, 0.1, 0.2, 0.3, 0.4],
    help="Go2 only: fix recovery share instead of using the curriculum",
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=2048)
  parser.add_argument("--batch-size", type=int, default=2048)
  parser.add_argument("--buffer-size", type=int, default=384)
  parser.add_argument("--collect", type=int, default=4)
  parser.add_argument("--warmup", type=int, default=320)
  parser.add_argument("--wm-batches", type=int, default=6)
  parser.add_argument("--wm-horizon", type=int, default=12)
  parser.add_argument("--horizon", type=int, default=32)
  parser.add_argument(
    "--probe-interval",
    type=int,
    default=2000,
    help="Control steps between locomotion evaluations",
  )
  parser.add_argument(
    "--steps", type=int, default=2400000, help="Total control steps per environment"
  )
  parser.add_argument("--seed", type=int, default=42)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument("--resume")
  mode.add_argument(
    "--eval-recovery",
    metavar="CHECKPOINT",
    help="Evaluate unassisted standing from low Recovery frames",
  )
  parser.add_argument("--log-dir", default=None)
  args = parser.parse_args()
  go2 = args.task == "go2"
  if not go2 and args.recovery_fraction is not None:
    parser.error("--recovery-fraction is Go2 only")
  if args.log_dir is None:
    args.log_dir = (
      "logs/amp_go2"
      if go2 and not args.eval_recovery
      else ("logs/go2_eval/" if go2 else "logs/amp_wm/")
      + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
  args.to_dir = str(Path(args.to_dir).expanduser().resolve())
  root = Path(args.amp_root).expanduser().resolve()
  if not (root / f"src/tasks/amp_loco/config/{args.task}/env_cfgs.py").is_file():
    parser.error(f"Missing AMP_mjlab checkout at {root}")
  if (
    min(
      args.batch_size,
      args.collect,
      args.wm_batches,
      args.horizon,
      args.wm_horizon,
      args.probe_interval,
    )
    < 1
    or args.num_envs < 3
    or args.batch_size * args.horizon < 4
  ):
    parser.error("Need positive batch sizes/horizons and at least 3 environments")
  if args.buffer_size < max(4, args.warmup, args.wm_horizon + 1, args.collect):
    parser.error("Replay buffer too small for history, warmup or WM horizon")
  sys.path[:0] = [str(root), str(Path(__file__).resolve().parents[2])]
  # The learners still capture CUDA graphs. Avoid a separate Inductor build.
  os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
  import torch
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.envs.amp_world_model import make_amp_cfg
  from supermimic.runners.amp_curriculum import make_probe_env, setup_training
  from supermimic.runners.amp_runner import AmpRunner, evaluate_recovery

  torch.manual_seed(args.seed)
  torch.set_float32_matmul_precision("high")
  if go2:
    from supermimic.envs.go2_amp import make_go2_cfg

    cfg = make_go2_cfg(args)
  else:
    cfg = make_amp_cfg()
    cfg.events.pop("push_robot", None)
    if args.eval_recovery:
      cfg.events.pop("recovery_assist_force")
      cfg.curriculum.clear()
      cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 1.0
      cfg.commands["twist"].rel_standing_envs = 1.0
    else:
      setup_training(cfg)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  log_dir = Path(args.log_dir)
  log_dir.mkdir(parents=True, exist_ok=True)
  if (log_dir / "latest.pt").exists():
    parser.error("Choose a new --log-dir to preserve existing checkpoints")
  reward_std = {
    name: term.params["std"]
    for name, term in cfg.rewards.items()
    if "std" in term.params
  }
  print(f"Reward std = {reward_std} | task={args.task}", flush=True)
  (log_dir / "config.json").write_text(
    json.dumps({**vars(args), "reward_std": reward_std}, indent=2)
  )
  (log_dir / "pid").write_text(str(os.getpid()))
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    if args.eval_recovery:
      result = json.dumps(evaluate_recovery(env, args.eval_recovery), indent=2)
      (log_dir / "recovery.json").write_text(result)
      print(result)
    else:
      probe = make_probe_env(
        args.device, args.seed + 1, cfg=make_go2_cfg(args, probe=True) if go2 else None
      )
      try:
        AmpRunner(env, args, log_dir, probe).run()
      finally:
        probe.close()
  finally:
    env.close()


if __name__ == "__main__":
  main()
