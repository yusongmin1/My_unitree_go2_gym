"""Stage two, closed-loop evaluation and interactive playback for Go2 SET."""
import argparse
from dataclasses import asdict
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").resolve()))
os.environ.setdefault("MJLAB_WARP_QUIET", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from go2_stand.agile_data import TASKS, OBS_DIM, STYLE_DIM
from go2_stand.config import training_events
from go2_stand.estimator import SET, History, fit
from go2_stand.objectives import cmd, contacts


class ClosedLoop:
    """The policy sees estimated height and velocity only, including signal clearing."""
    def __init__(self, env, policy, model):
        self.env = env
        self.policy = policy
        self.history = History(model, env.num_envs)
        self.term = cmd(env.unwrapped)
        self.term.use_estimate = True

    @torch.no_grad()
    def __call__(self, obs):
        x = obs["actor"]
        self.prediction = self.history.step(x[:, :OBS_DIM], self.env.episode_length_buf == 0)
        self.term.update_signal(self.prediction[:, 0])
        estimated = x.clone()
        estimated[:, -4:] = self.prediction
        estimated[:, OBS_DIM-1] = self.term.command[:, 4]
        return self.policy(obs.clone(False).set("actor", estimated))


def latest(skill):
    root = Path("logs/rsl_rl") / f"go2_set_{skill.lower()}"
    paths = list(root.glob("*/model_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No teacher under {root}. Run scripts/train_agile.sh {skill}")
    return max(paths, key=lambda p: (p.parent.name, int(p.stem.split("_")[-1])))


@torch.no_grad()
def collect(env, policy, steps):
    obs = env.get_observations()
    data = obs["actor"].new_empty((env.num_envs, steps, OBS_DIM+4))
    reset = torch.zeros((env.num_envs, steps), dtype=torch.bool, device=env.device)
    reset[:, 0] = True
    for i in range(steps):
        data[:, i] = obs["actor"]
        obs, _, done, _ = env.step(policy(obs))
        if i+1 < steps:
            reset[:, i+1] = done.bool()
    return data, reset


@torch.inference_mode()
def evaluate(env, policy, args, model):
    sim, n = env.unwrapped, env.num_envs
    t = cmd(sim)
    if model is not None:
        policy = ClosedLoop(env, policy, model)
    # Vary the command across trials, keeping it constant through each maneuver.
    speed = torch.linspace(args.vx-args.spread, args.vx+args.spread, n, device=env.device)
    if n == 1:
        speed.fill_(args.vx)
    t.set_command(target=args.height)
    t.buf[:, 0] = speed
    obs = env.get_observations()
    alive = torch.ones(n, device=env.device, dtype=torch.bool)
    peak = torch.zeros_like(speed)
    rotation = torch.zeros_like(speed)
    inverted = ~alive
    landed = ~alive
    air = torch.zeros_like(speed)
    max_air = air.clone()
    run_in, run_out, errors, gravity = [], [], [], []
    video = None
    if args.video:
        import imageio_ffmpeg
        args.video.parent.mkdir(parents=True, exist_ok=True)
        video = imageio_ffmpeg.write_frames(str(args.video), (960, 544), fps=25,
                                            codec="libx264", quality=8)
        video.send(None)
    start = 100
    end = start + t.nframes
    for i in range(end + 100):
        if i == start:
            t.trigger(alive, args.mirror)
            target = t.command[:, 3].clone()
            origin = sim.scene["robot"].data.root_link_pos_w[:, 0].clone()
        x = obs["actor"]
        x[:, STYLE_DIM:OBS_DIM] = t.command
        actions = policy(obs)
        if model is not None:
            error = (policy.prediction - x[:, -4:]).square()
            errors.append(error.masked_fill(~alive[:, None], torch.nan))
        obs, _, done, _ = env.step(actions)
        alive &= ~done.bool()
        d = sim.scene["robot"].data
        if video is not None and i % 2 == 0:
            if alive[0]:
                video.send(sim.render().copy())
            else:
                video.close()
                video = None
        if start-30 <= i < start:
            run_in.append(d.root_link_lin_vel_w[:, 0])
        if start <= i < end:
            h = obs["actor"][:, -4]
            peak = torch.maximum(peak, torch.where(alive, h, 0.))
            inverted |= alive & (d.projected_gravity_b[:, 2] > .65)
            axis = 1 if args.skill == "RB" else 0
            rotation += d.root_link_ang_vel_b[:, axis] * sim.step_dt * alive
            on = contacts(sim).bool().any(1)
            air = torch.where(alive & ~on, air + sim.step_dt, 0.)
            max_air = torch.maximum(max_air, air)
            landed |= alive & on & (max_air >= .1) & (d.projected_gravity_b[:, 2] < -.8)
            if i == end-1:
                distance = d.root_link_pos_w[:, 0] - origin
        if i >= end+50:
            run_out.append(d.root_link_lin_vel_w[:, 0])
            gravity.append(-d.projected_gravity_b[:, 2])
    if video is not None:
        video.close()
    before, after = [torch.stack(x).mean(0) for x in (run_in, run_out)]
    upright = torch.stack(gravity).amin(0) > .8
    hit = peak >= target-.02
    if args.skill == "RJ":
        skill_ok = (distance >= .35) & ~inverted
    else:
        sign = 1 if args.skill == "RS" and args.mirror else -1
        skill_ok = inverted & ((sign*rotation - 2*torch.pi).abs() < 1.25)
    recovered = alive & upright & landed
    success = recovered & skill_ok & hit & (before > .1) & (after > .1)
    print(f"{args.skill} {'SET' if model is not None else 'GT'} n={n} mirror={args.mirror}")
    for name, ok in (("height", hit), ("air", max_air >= .1), ("inverted", inverted),
                     ("skill", skill_ok), ("landed", landed), ("survived", alive),
                     ("recovered", recovered), ("run-skill-run", success)):
        print(f"{name} {ok.sum().item()}/{n}")
    print(f"peak CoM={peak.mean():.3f} m, max air={max_air.mean():.3f} s, "
          f"rotation={rotation.mean():.3f} rad, vx in={before.mean():.3f} m/s")
    if alive.any():
        print(f"survivors vx out={after[alive].mean():.3f} m/s, dx={distance[alive].mean():.3f} m")
    if errors:
        print("closed-loop RMSE h,vx,vy,vz", torch.stack(errors).nanmean((0, 1)).sqrt().tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "eval", "play", "benchmark"])
    p.add_argument("skill", choices=TASKS)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--estimator", type=Path, help="SET output for fit, input for eval")
    p.add_argument("--set", action="store_true", help="Load SET next to the teacher for eval/play")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=750)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--vx", type=float, default=.5)
    p.add_argument("--spread", type=float, default=.15)
    p.add_argument("--height", type=float)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--unguided", action="store_true")
    p.add_argument("--video", type=Path)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()
    if args.video and args.mode != "eval":
        p.error("--video requires eval")
    if min(args.envs, args.batch, args.updates) < 1 or args.steps < 20:
        p.error("Need positive envs, batch, updates and at least 20 steps")
    if args.mirror and args.skill != "RS":
        p.error("--mirror only applies to RS")
    args.checkpoint = args.checkpoint or latest(args.skill)
    if args.set:
        if args.mode not in ("eval", "play") or args.estimator:
            p.error("--set is for eval/play without an explicit --estimator")
        args.estimator = args.checkpoint.with_name(f"set_{args.checkpoint.stem}.pt")
    if args.mode == "benchmark":
        # Keep the teacher fixed even when a training run is still writing checkpoints.
        from copy import copy
        train = copy(args)
        train.mode = "fit"
        train.seed += 1
        train.estimator = args.estimator or args.checkpoint.with_name(f"set_{args.checkpoint.stem}.pt")
        run(train)
        args.mode = "eval"
        for mirror in ([False, True] if args.skill == "RS" else [False]):
            args.mirror = mirror
            args.estimator = None
            run(args)
            args.estimator = train.estimator
            run(args)
    else:
        run(args)


def run(args):
    task = TASKS[args.skill]
    checkpoint = args.checkpoint
    print(f"Using teacher {checkpoint}")
    if args.mode == "play":
        args.envs = 1
    fitting = args.mode == "fit"
    cfg, rl = load_env_cfg(task, play=not fitting), load_rl_cfg(task)
    cfg.scene.num_envs, cfg.seed = args.envs, args.seed
    cfg.commands["cmd"].curriculum_steps = 0
    cfg.commands["cmd"].guided = not args.unguided
    if args.mode == "eval":
        cfg.events["joint_reset"] = training_events()["joint_reset"]
    cfg.viewer.width, cfg.viewer.height = 960, 544
    cfg.viewer.max_extra_envs = 0
    cfg.viewer.distance = 1.85
    cfg.viewer.azimuth = 155. if args.skill == "RS" else 108.
    cfg.viewer.elevation = -14.
    sim = ManagerBasedRlEnv(cfg=cfg, device=args.device,
                            render_mode="rgb_array" if args.video else None)
    env = RslRlVecEnvWrapper(sim, clip_actions=rl.clip_actions)
    try:
        runner = MjlabOnPolicyRunner(env, asdict(rl), device=args.device)
        runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        if fitting:
            data, reset = collect(env, policy, args.steps)
            output = args.estimator or checkpoint.with_name(f"set_{checkpoint.stem}.pt")
            if output.resolve() == checkpoint.resolve():
                p.error("SET cannot overwrite the teacher")
            fit(data, reset, args.updates, args.batch, output, args.skill)
            print(f"Saved {output}")
        else:
            model = None
            if args.estimator:
                saved = torch.load(args.estimator, map_location=args.device, weights_only=True)
                print(f"Using SET trained on {saved['skill']}")
                model = SET().to(args.device).eval()
                model.load_state_dict(saved["model"])
            if args.mode == "play":
                from mjlab.viewer import ViserPlayViewer
                if model is not None:
                    policy = ClosedLoop(env, policy, model)
                ViserPlayViewer(env, policy).run()
            else:
                evaluate(env, policy, args, model)
    finally:
        env.close()


if __name__ == "__main__":
    main()
