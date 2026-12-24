"""Closed-loop, flat-ground MoB tests, with measured contacts and survival time."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from go2_wtw import EXPERIMENT, TASK, GAITS, OFFSETS
from go2_wtw.learning import Runner


def latest():
    root = Path(__file__).resolve().parent / "logs" / "rsl_rl" / EXPERIMENT
    files = [f for f in root.glob("*/model_*.pt") if not f.parent.name.endswith("_smoke")]
    if not files:
        raise FileNotFoundError(f"No training checkpoint under {root}. Run ./train.sh first.")
    return max(files, key=lambda f: f.stat().st_mtime_ns)


def cases():
    for gait, offsets in zip(GAITS, OFFSETS):
        for frequency in (2., 3., 4.):
            for vx in (0., 1., 2., 3.):
                yield gait, (vx, 0., 0., *offsets, frequency, .30, 0., .28, .09)
        for vx, vy, yaw in ((-.5, 0., 0.), (0., .4, 0.), (0., 0., 1.)):
            yield gait, (vx, vy, yaw, *offsets, 3., .30, 0., .28, .09)
        for posture in ((.2, 0., .28, .09), (.36, 0., .28, .09), (.3, .2, .35, .15)):
            yield gait, (.5, 0., 0., *offsets, 3., *posture)


@torch.inference_mode()
def evaluate(checkpoint, device, steps, output):
    tests = list(cases())
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = len(tests)
    cfg.episode_length_s = (steps + 2)*.02
    agent = load_rl_cfg(TASK)
    base = ManagerBasedRlEnv(cfg, device=device)
    cmd = base.command_manager.get_term("mob")
    cmd.fixed = torch.tensor([row for _, row in tests], device=device)
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    try:
        runner = Runner(env, asdict(agent), device=device)
        runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
        policy = runner.get_inference_policy(device=device)
        obs = env.get_observations()
        d = base.scene["robot"].data
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=device)
        survived = torch.zeros_like(alive, dtype=torch.long)
        samples = []
        # Ignore the first second and all data after the first fall.
        for i in range(steps):
            desired = cmd.feet < .5
            obs, reward, done, _ = env.step(policy(obs))
            alive &= ~done.bool()
            survived += alive
            if i < 50:
                continue
            on = base.scene["feet"].data.found > 0
            agreement = (desired == on).float().mean(1)
            power = (d.joint_vel * d.qfrc_actuator).abs().sum(1)
            feet = d.site_pos_w[:, cmd.site_ids]
            w, x, y, z = d.root_link_quat_w.unbind(1)
            angle = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))[:, None]
            lateral = angle.cos()*feet[:, :, 1]-angle.sin()*feet[:, :, 0]
            width = (lateral * cmd.left).sum(1)/2.
            pitch = d.projected_gravity_b[:, 0].clamp(-1., 1.).asin()
            swing_max = (feet[:, :, 2]-.022).amax(1)
            data = torch.stack((d.root_link_lin_vel_b[:, 0], d.root_link_lin_vel_b[:, 1],
                                d.root_link_ang_vel_w[:, 2], d.root_link_pos_w[:, 2],
                                agreement, power, reward, pitch, width, swing_max), dim=1)
            samples.append((data, alive.clone()))
        values = torch.stack([v for v, _ in samples])
        if not torch.isfinite(values).all():
            raise RuntimeError("Non-finite evaluation data")
        mask = torch.stack([a for _, a in samples])
        stats = values.masked_fill(~mask[:, :, None], torch.nan).nanmean(0)
        # Peak clearance is measured only on surviving frames.
        peaks = values[:, :, -1].masked_fill(~mask, -torch.inf).amax(0)
        stats[:, -1] = peaks.masked_fill(~mask.any(0), torch.nan)
        rows = []
        print("Checkpoint", checkpoint)
        print("gait   Hz  cmd_vx     vx     vy    yaw height contact abs_W alive_s")
        for (gait, b), measurements, n in zip(tests, stats.tolist(), survived.tolist()):
            rows.append([gait, *b[:3], *b[6:], *measurements, n*base.step_dt])
            if b[6] == 3 and b[0] in (0., 1.) and b[1] == b[2] == 0.:
                print(f"{gait:6} {b[6]:.0f} {b[0]:7.1f}",
                      " ".join(f"{v:6.3f}" for v in measurements[:6]), f"{n*base.step_dt:6.2f}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["gait", "cmd_vx", "cmd_vy", "cmd_yaw", "hz", "cmd_height",
                             "cmd_pitch", "cmd_width", "cmd_swing", "vx", "vy", "yaw",
                             "height", "contact_match", "abs_power_W", "reward",
                             "pitch", "width", "peak_clearance", "survival_s"])
            writer.writerows(rows)
        print(f"{len(rows)} cases saved to {output}")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()
    if args.steps <= 50:
        parser.error("Choose more than 50 steps to allow 1 s of settling.")
    path = args.checkpoint or latest()
    evaluate(path, args.device, args.steps, args.output or path.with_suffix(".csv"))
