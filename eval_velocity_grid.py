"""Sweep commanded vx and yaw rate. Save forward and yaw tracking RMSE maps."""
import argparse
from pathlib import Path

import numpy as np
import torch

from go2_stand.checkpoints import resolve_checkpoint
from go2_stand.motion import MODE_SPEED

# File numbers follow the reference plots. Controller IDs follow the stand task.
GAITS = {"quad": (0, 0), "hand": (1, 2), "leg": (2, 1)}


def axis(limit, step):
    count = int(np.floor(limit / step + 1e-8))
    if count < 1:
        raise ValueError("Grid step exceeds the axis range")
    return np.arange(-count, count + 1) * step


def grid(name, args):
    if args.reference_range:
        limits = (1., 1.) if name == "quad" else (.4, .5)
    else:
        speed = MODE_SPEED[GAITS[name][1]]
        limits = (speed[0], speed[2])
    x, y = (axis(limit, args.step) for limit in limits)
    vx, yaw = np.meshgrid(x, y, indexing="ij")
    mode = np.full_like(vx, GAITS[name][1])
    return x, y, np.stack((mode, vx, yaw), -1).reshape(-1, 3)


def steps(args, dt):
    return round(args.warmup / dt), max(1, round(args.record / dt))


@torch.inference_mode()
def parallel(args, commands):
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from go2_stand import HIM_TASK, TASK, objectives

    task = HIM_TASK if args.him else TASK
    cfg, rl = load_env_cfg(task, play=True), load_rl_cfg(task)
    cfg.seed = 73
    cfg.scene.num_envs = len(commands)
    cfg.episode_length_s = args.warmup + args.record + 2
    sim = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        env = RslRlVecEnvWrapper(sim, clip_actions=rl.clip_actions)
        runner = MjlabOnPolicyRunner(env, asdict(rl), device=args.device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        term = objectives.cmd(sim)
        term.set_command(0)
        # Same initial phase at every grid point, including the native backend.
        term.phase.zero_()
        targets = torch.as_tensor(commands, device=args.device, dtype=torch.float32)
        term.buf[:, 3:6] = term.codes[targets[:, 0].long()]
        term.buf[:, 0] = targets[:, 1]
        term.buf[:, 2] = targets[:, 2]
        term._update_command()
        sim.obs_buf = sim.observation_manager.compute(update_history=True)
        obs = env.get_observations()
        # HIM actor observations are (N, history, 51) with the newest frame last.
        current = obs["actor"][:, -1] if args.him else obs["actor"]
        torch.testing.assert_close(current[:, :9], term.command)
        warm, record = steps(args, sim.step_dt)
        total = torch.zeros_like(targets[:, 1:])
        failed = torch.zeros(len(commands), dtype=torch.bool, device=args.device)
        for k in range(warm + record):
            obs, _, done, _ = env.step(policy(obs))
            failed |= done.bool().reshape(-1)
            if k >= warm:
                delta = objectives.twist(sim)[:, [0, 2]] - targets[:, 1:]
                total += delta.square()
        total[failed] = float("nan")
        return (total / record).sqrt().cpu().numpy()
    finally:
        sim.close()


@torch.inference_mode()
def native(args, commands):
    import mujoco
    import sim2sim as s

    cfg = s.Sim2simCfg()
    bot = cfg.robot_config
    model = s.build_model(cfg)
    data = mujoco.MjData(model)
    index = s.make_index(model, cfg)
    policy, _ = s.load_policy(args.checkpoint, args.him)
    term = s.Command()
    dt = model.opt.timestep * cfg.sim_config.decimation
    warm, record = steps(args, dt)
    result = np.full((len(commands), 2), np.nan)
    for i, (mode, vx, yaw) in enumerate(commands):
        s.reset_state(model, data, index, term, bot.init_height)
        policy.reset()
        term.set_command(int(mode), vx, 0., yaw)
        action = np.zeros(12, dtype=np.float32)
        total = np.zeros(2)
        for k in range(warm + record):
            obs = torch.from_numpy(s.get_obs(data, index, term, action))[None]
            action = policy(obs).clamp(-bot.clip_actions, bot.clip_actions)[0].numpy()
            target = term.reference()[0].numpy() + bot.action_scale * action
            if not np.isfinite(target).all():
                break
            data.ctrl[:] = target[index["order"]]
            mujoco.mj_step(model, data, nstep=cfg.sim_config.decimation)
            mujoco.mj_forward(model, data)
            term.compute(dt)
            if s.fallen(data, index):
                break
            if k >= warm:
                total += (s.twist(data, index["root"])[[0, 2]] - [vx, yaw]) ** 2
        else:
            result[i] = np.sqrt(total / record)
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(commands)}", flush=True)
    return result


def heatmap(path, x, y, values, title, units):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap("magma").with_extremes(bad="#b9c7ce")
    image = ax.imshow(values.T, origin="lower", aspect="auto", interpolation="nearest",
                      extent=(x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy), cmap=cmap)
    ax.set(xlabel="cmd vx [m/s]", ylabel="cmd yaw [rad/s]", title=title)
    invalid = (~np.isfinite(values)).sum()
    if invalid:
        ax.legend(handles=[Patch(color="#b9c7ce", label=f"Failed ({invalid}/{values.size})")],
                  loc="upper right", fontsize=9)
    if invalid < values.size:
        fig.colorbar(image, ax=ax, label=f"RMSE [{units}]")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gaits", nargs="+", choices=GAITS, default=list(GAITS))
    parser.add_argument("--step", type=float, default=.05)
    parser.add_argument("--warmup", type=float, default=3.)
    parser.add_argument("--record", type=float, default=5.)
    parser.add_argument("--reference-range", action="store_true")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 for mjlab, cpu for native MuJoCo")
    parser.add_argument("--him", action="store_true", help="Load a HIM checkpoint (go2_stand_him)")
    parser.add_argument("--out", type=Path, help="Default logs/velocity_grid, or logs/velocity_grid_him with --him")
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("logs/velocity_grid_him" if args.him else "logs/velocity_grid")
    if not np.isfinite([args.step, args.warmup, args.record]).all() or min(args.step, args.record) <= 0 or args.warmup < 0:
        parser.error("Use positive step and record duration, and nonnegative warmup")
    torch.set_num_threads(1)
    args.checkpoint, _ = resolve_checkpoint(args.checkpoint, args.him)
    args.out.mkdir(parents=True, exist_ok=True)
    grids = {name: grid(name, args) for name in args.gaits}
    commands = np.concatenate([g[2] for g in grids.values()])
    print(f"{args.checkpoint} | {len(commands)} commands | {args.device}", flush=True)
    result = (native if args.device == "cpu" else parallel)(args, commands)
    offset = 0
    for name, (x, y, batch) in grids.items():
        number, mode = GAITS[name]
        prefix = f"gait{number}_{name}"
        values = result[offset:offset+len(batch)].reshape(len(x), len(y), 2)
        offset += len(batch)
        valid = np.isfinite(values).all(-1)
        values[~valid] = np.nan
        np.savez_compressed(args.out / f"{prefix}.npz", vx=x, yaw=y, valid=valid,
                            lin_rmse=values[..., 0], ang_rmse=values[..., 1], mode=mode,
                            checkpoint=str(args.checkpoint.resolve()), device=args.device,
                            warmup=args.warmup, record=args.record)
        for i, (suffix, label, units) in enumerate([("lin", "lin vel", "m/s"), ("ang", "yaw rate", "rad/s")]):
            heatmap(args.out / f"{prefix}_{suffix}.png", x, y, values[..., i],
                    f"{name} {label} RMSE", units)
        print(f"{args.out / prefix}: {valid.sum()}/{valid.size} valid")


if __name__ == "__main__":
    main()
