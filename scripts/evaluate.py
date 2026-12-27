"""Evaluate live checkpoints without counting auto-resets as successful switches."""
import argparse
from dataclasses import asdict
from pathlib import Path
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from go2_stand import HIM_TASK, NOREF_HIM_TASK, NOREF_TASK, TASK, ACTOR_DIM
from go2_stand.checkpoints import resolve_checkpoint
from go2_stand import objectives as obj


def current_frame(obs):
    # HIM actors observe (N, history, 51) with the newest frame last.
    return obs if obs.dim() == 2 else obs[:, -1]


@torch.inference_mode()
def evaluate(args):
    ckpt, _ = resolve_checkpoint(args.checkpoint, him=args.him, noref=args.noref)
    task = ((NOREF_HIM_TASK if args.him else NOREF_TASK) if args.noref
            else (HIM_TASK if args.him else TASK))
    cfg, rl = load_env_cfg(task, play=True), load_rl_cfg(task)
    n = args.trials
    cfg.scene.num_envs = n * 4
    cfg.seed = 73
    cfg.viewer.width, cfg.viewer.height = 960, 544
    cfg.viewer.max_extra_envs = 0
    cfg.viewer.distance, cfg.viewer.azimuth, cfg.viewer.elevation = 1.65, 115., -14.
    sim = ManagerBasedRlEnv(cfg=cfg, device=args.device,
                            render_mode="rgb_array" if args.video else None)
    env = RslRlVecEnvWrapper(sim, clip_actions=rl.clip_actions)
    runner = MjlabOnPolicyRunner(env, asdict(rl), device=args.device)
    runner.load(str(ckpt), load_cfg={"actor": True}, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    print(f"Evaluating {ckpt}")
    video = None
    if args.video:
        import imageio_ffmpeg
        video = imageio_ffmpeg.write_frames(str(args.video), (960, 544), fps=25,
                                             codec="libx264", quality=8)
        video.send(None)
    # Parallel groups test both directions at zero speed and while moving.
    groups = [(order, velocity) for order in ((0,1,2,0), (0,2,1,0))
              for velocity in ((0., 0., 0.), tuple(args.velocity))]
    t = obj.cmd(sim)
    alive = torch.ones(4*n, device=args.device, dtype=torch.bool)
    assert sim.scene["feet"].primary_names == [f"{s}_foot_collision" for s in ("FL","FR","RL","RR")]
    assert (t.command[:, 3] == 1).all()
    for stage, duration in enumerate((2., 4., 4., 4.)):
        for i, (order, velocity) in enumerate(groups):
            t.set_command(order[stage], *velocity, env_ids=slice(i*n, (i+1)*n))
        obs = env.get_observations()
        frame = current_frame(obs["actor"])
        assert frame.shape[-1] == ACTOR_DIM
        torch.testing.assert_close(frame[:, :9], t.command)
        torch.testing.assert_close(frame, obs["critic"][:, :ACTOR_DIM])
        hips = []
        records = []
        raised_since_contact = torch.zeros(4*n, 4, device=args.device, dtype=torch.bool)
        landings = torch.zeros_like(raised_since_contact, dtype=torch.int32)
        for k in range(round(duration/sim.step_dt)):
            obs, _, done, _ = env.step(policy(obs))
            alive &= ~done.bool()
            if video is not None and k % 2 == 0:
                if alive[0].item():
                    video.send(sim.render().copy())
                else:
                    video.close()
                    video = None
                    print("Recorded trial terminated, stopping video.")
            # Use the last 1.5 s of each command to exclude the transition.
            if k < round((duration-1.5)/sim.step_dt):
                continue
            hips.append(obj.hip_angles(sim).abs().rad2deg())
            feet = obj.contacts(sim).bool()
            active, swing = t.gait()
            support = ((feet & active).any(1) & ~(feet & ~active).any(1)
                       & (obj.gravity_error(sim) < .07))
            delta = obj.velocity_delta(sim)
            raised = (obj.clearance(sim) > .02) & ~feet
            raised_since_contact |= raised & active
            landings += raised_since_contact & feet & active
            raised_since_contact &= ~feet
            matches = torch.where(swing > .25, raised, feet)
            gait = (matches & active).sum(1) / active.sum(1)
            records.append(torch.stack((alive, support, gait, delta[:, :2].square().sum(1),
                                        delta[:, 2].square(), delta[:, :2].norm(dim=1),
                                        delta[:, 2].abs()), dim=1))
        hips = torch.stack(hips).reshape(-1, 4, n, 4).cpu()
        stats = torch.stack(records).reshape(-1, 4, n, 7).cpu()
        # A zero-velocity quad hold stands still, so it needs no repeated lifts.
        repeated = ((landings >= 2) | ~active | t.standing()[:, None]).all(1).reshape(4, n).cpu()
        for i, (order, velocity) in enumerate(groups):
            good = stats[-1, i, :, 0].bool()
            result = f"{order[:stage+1]} cmd={velocity} survived={int(good.sum())}/{n}"
            if good.any():
                vals = stats[:, i, good].mean((0, 1))
                support_legs = (slice(None), slice(2, 4), slice(0, 2))[order[stage]]
                angles = hips[:, i, good, support_legs]
                marching = (stats[:, i, :, 1].mean(0) >= .9) & repeated[i] & good
                result += (f" marching={int(marching.sum())}/{n} support={vals[1]:.1%} gait_match={vals[2]:.1%}"
                           f" error_vel_xy={vals[5]:.3f} error_vel_yaw={vals[6]:.3f}"
                           f" xy_rmse={vals[3].sqrt():.3f} yaw_rmse={vals[4].sqrt():.3f}"
                           f" hip_abs_deg={angles.mean():.2f} hip_p95_deg={angles.quantile(.95):.2f}")
            print(result)
        if not alive.any():
            print("All trials terminated. No later switch was reached.")
            break
    if video is not None:
        video.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--him", action="store_true")
    parser.add_argument("--noref", action="store_true")
    parser.add_argument("--video", type=Path, help="Save first zero-speed trial as MP4")
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--velocity", type=float, nargs=3, default=(.18, 0., .2))
    evaluate(parser.parse_args())
