"""Compare gait statistics of stand-switch checkpoints under fixed commands."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from go2_stand import HIM_TASK, NOREF_HIM_TASK, NOREF_TASK, TASK
from go2_stand import objectives as obj
from go2_stand.checkpoints import resolve_checkpoint
from go2_stand.motion import SWING

# mode, vx, vy, wz
CASES = [(0, 0., 0., 0.), (0, .5, 0., 0.), (0, 1., 0., 0.), (0, 0., .5, 0.), (0, 0., 0., 1.),
         (0, .5, .3, .5), (1, 0., 0., 0.), (1, .3, 0., 0.), (2, 0., 0., 0.), (2, .3, 0., 0.)]
SETTLE_S, MEASURE_S = 3., 4.
COLUMNS = ("alive", "vx", "vy", "wz", "freq", "duty", "peak", "clock", "sync", "slip",
           "tilt", "|vz|", "rate", "tau")


@torch.inference_mode()
def analyze(task, checkpoint, device):
    cfg, rl = load_env_cfg(task, play=True), load_rl_cfg(task)
    cfg.scene.num_envs = len(CASES)
    sim = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(sim, clip_actions=rl.clip_actions)
    runner = load_runner_cls(task)(env, asdict(rl), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
    policy = runner.get_inference_policy(device=device)
    term, data = obj.cmd(sim), sim.scene["robot"].data
    for i, (mode, *velocity) in enumerate(CASES):
        term.set_command(mode, *velocity, env_ids=slice(i, i + 1))
    obs = env.get_observations()
    n, dt = len(CASES), sim.step_dt
    alive = torch.ones(n, dtype=torch.bool, device=device)
    rows = []
    feet_on, heights, schedule = [], [], []
    for k in range(round((SETTLE_S + MEASURE_S) / dt)):
        obs, _, done, _ = env.step(policy(obs))
        alive &= ~done.bool()
        if k < round(SETTLE_S / dt):
            continue
        on = obj.contacts(sim)
        local = (term.phase[:, None] + (1 - term.legs) / 4) % 1.
        feet_on.append(on)
        heights.append(obj.clearance(sim))
        schedule.append((local >= SWING) | term.standing()[:, None])
        g = data.projected_gravity_b
        speed = data.site_lin_vel_w[:, term.site_ids, :2].norm(dim=2)
        rows.append(torch.stack((
            *obj.twist(sim).unbind(1),
            (on * speed).sum(1) / on.sum(1).clamp_min(1),
            torch.acos((-g[:, 2] * term.posture()[0].cos()
                        + g[:, 0] * term.posture()[0].sin()).clamp(-1, 1)).rad2deg(),
            data.root_link_lin_vel_w[:, 2].abs(),
            (sim.action_manager.action - sim.action_manager.prev_action).square().sum(1),
            data.actuator_force.square().mean(1).sqrt(),
        ), 1))
    active, _ = term.gait()
    on = torch.stack(feet_on).bool()          # T x N x 4
    z = torch.stack(heights)
    stance = torch.stack(schedule)
    stats = torch.stack(rows).mean(0)         # N x 8
    seconds = on.shape[0] * dt
    # Completed flights per active leg. A real step reaches 1 cm, shorter
    # flights are contact chatter.
    peak_per_flight = []
    for e in range(n):
        peaks = []
        for leg in range(4):
            if not active[e, leg]:
                continue
            air, top = False, 0.
            for t in range(on.shape[0]):
                if not on[t, e, leg]:
                    air, top = True, max(top, z[t, e, leg].item())
                elif air:
                    peaks.append(top)
                    air, top = False, 0.
        peak_per_flight.append(peaks)
    result = []
    for e in range(n):
        a = active[e]
        legs = a.sum().item()
        real = [p for p in peak_per_flight[e] if p > .01]
        freq = len(real) / seconds / legs
        duty = on[:, e, a].float().mean().item()
        peak = sum(real) / len(real) if real else 0.
        clock = (on[:, e, a] == stance[:, e, a]).float().mean().item()
        if legs == 4:
            sync = ((on[:, e, 0] == on[:, e, 3]) & (on[:, e, 1] == on[:, e, 2])).float().mean().item()
        else:
            pair = on[:, e, a]
            sync = (pair[:, 0] != pair[:, 1]).float().mean().item()
        s = stats[e].tolist()
        result.append((alive[e].item(), s[0], s[1], s[2], freq, duty, peak, clock, sync,
                       s[3], s[4], s[5], s[6], s[7]))
    env.close()
    return result


def print_table(name, result):
    print(f"\n{name}")
    print(f"{'mode cmd':22}" + "".join(f"{c:>7}" for c in COLUMNS))
    for (mode, *v), row in zip(CASES, result):
        label = f"{'QRF'[mode]} ({v[0]:.1f},{v[1]:.1f},{v[2]:.1f})"
        print(f"{label:22}" + "".join(f"{x:7.3f}" for x in row))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--reference-checkpoint", type=Path,
                   help="Also analyze a reference-motion checkpoint of the same actor type")
    p.add_argument("--him", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    noref = NOREF_HIM_TASK if args.him else NOREF_TASK
    ckpt, _ = resolve_checkpoint(args.checkpoint, him=args.him, noref=True)
    print_table(f"No reference: {ckpt}", analyze(noref, ckpt, args.device))
    if args.reference_checkpoint:
        ref = HIM_TASK if args.him else TASK
        print_table(f"Reference: {args.reference_checkpoint}",
                    analyze(ref, args.reference_checkpoint, args.device))
