"""Optional offline PD calibration. Never overwrite packaged offsets automatically."""
import argparse
from pathlib import Path

import mujoco
from mujoco.rollout import rollout
import numpy as np
from scipy.interpolate import CubicSpline

from go2_stand.agile_data import ROOT, CLIPS, KP, KD, read, targets
from sim2sim import Sim2simCfg, build_model

IDLE = np.tile([0., .82, -1.64], 4)
INIT = np.r_[0., 0, 0, .3141, 1., 0, 0, 0, IDLE, np.zeros(18)]
START = 34


def approach_pool(sim, action, rng):
    """Reach the start of push-off from different trot speeds and phases."""
    count = 180
    strides = np.stack([targets(read(ROOT / f"amp/TO/go2_trot_forward_v{v}.npz")).numpy()[42:63]
                        for v in (.3, .6)])
    w = rng.rand(count, 1, 1)
    strides = (1-w)*strides[0] + w*strides[1]
    rows = np.arange(count)[:, None]
    gait = strides[rows, (np.arange(100 + START)[None, :] + rows) % 21]
    blend = np.arange(START).clip(0, 12) / 12
    gait[:, 100:] += (action[:START]-IDLE) + (IDLE-gait[:, 100:])*blend[:, None]
    gait[:, :110] += rng.randn(count, 110, 12)*.024
    gait[:, 110:] += rng.randn(count, START-10, 12)*.001
    return sim(gait)[:, -1]


def optimize(sim, skill, warm=None):
    # Cross-entropy search over spline knots. Tie left/right legs for pitch
    # maneuvers and front/back legs for roll maneuvers.
    moving = warm is not None
    rng = np.random.RandomState(42 if moving else 73)
    clip = read(ROOT / f"go2_{CLIPS[skill][0]}.npz")
    action = targets(clip).numpy()
    t = np.arange(len(action))
    action = IDLE + (action-IDLE)*np.minimum(t, len(t)-t).clip(0, 12)[:, None]/12
    end = 97 if moving else (82 if skill == "RS" else 95)
    frames = slice(START+1, end+1)
    ang = clip["style"][frames, :3].numpy()
    z = clip["body_pos_w"][frames, 0, 2].numpy()
    quat = clip["body_quat_w"][frames, 0].numpy()
    knots = np.arange(START, 55 if skill == "RS" else 68, 3)
    basis = CubicSpline(knots, np.eye(len(knots))[:, 1:-1], extrapolate=False)
    basis = np.nan_to_num(basis(np.arange(START, end)))
    dim = len(knots)-2
    mean = np.zeros((dim, 6))
    if moving:
        mean = warm[3:31:3].astype("f").reshape(-1, 4, 3)[:, [0, 2]].reshape(-1, 6)
        pool = approach_pool(sim, action, rng)
    else:
        initial = sim(action[:START])[0, -1]
    std = np.ones_like(mean) * (.06 if moving else .21)
    best = np.inf
    n, repeats, rounds = (144, 6, 48) if moving else (288, 1, 70)
    for i in range(rounds):
        noise = mean + rng.randn(n, *mean.shape)*std
        noise[0] = mean
        if i:
            noise[1] = solution
        if skill == "RS":
            u = np.tile(noise, (1, 1, 2))
        else:
            sides = np.array([[1, 1, 1], [-1, 1, 1]])
            u = (noise.reshape(n, dim, 2, 1, 3)*sides).reshape(n, dim, 12)
        act = action[None, START:end] + basis @ u
        if moving:
            initial = np.tile(pool[rng.randint(len(pool), size=repeats)], (n, 1))
        s = sim(act.repeat(repeats, 0), initial)
        err = np.mean((s[:, :, 23:26]-ang)**2, axis=(1, 2))*.026
        err += np.mean((s[:, :, 3]-z)**2, axis=1)*20
        err += np.mean(1-np.sum(s[:, :, 4:8]*quat, axis=2)**2, axis=1)*5
        err += np.mean(noise**2, axis=(1, 2)).repeat(repeats)*2
        err += .04*np.mean(s[:, -5:, 20:23]**2, axis=(1, 2))
        if skill == "RS":
            err += .28*(s[:, :, 23].sum(1)*.02+6.28)**2 + .04*(s[:, 22:30, 23].mean(1)+14)**2
        if moving:
            err += .15*(s[:, :, 24].sum(1)*.02+6.28)**2
            err = err.reshape(n, repeats)
            err = err.mean(1) + .2*err.max(1)
        elite = np.argsort(err)[:12 if moving else 18]
        j = elite[0]
        if err[j] < best:
            best = err[j]
            solution = noise[j].copy()
            delta = basis @ u[j]
        mean = .8*noise[elite].mean(0) + .2*mean
        std = (.6*noise[elite].std(0) + .4*std).clip(.002, .1 if moving else .21)
    print(f"{skill} moving={moving} objective={best:.5f}", flush=True)
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--from-scratch", action="store_true",
                        help="Search a new stationary backflip before refining the running start")
    parser.add_argument("--output", type=Path, default=Path("logs/agile/pd_offsets.npz"))
    args = parser.parse_args()
    if args.output.resolve() == (ROOT/"pd_offsets.npz").resolve():
        parser.error("Write to a separate file for comparison")
    Sim2simCfg.robot_config.kps = np.tile(KP, 4)
    Sim2simCfg.robot_config.kds = np.tile(KD, 4)
    model = build_model(Sim2simCfg())
    workers = [mujoco.MjData(model) for _ in range(args.threads)]

    def simulate(action, initial=INIT):
        states, _ = rollout(model, workers, initial, action.repeat(4, axis=-2), persistent_pool=True)
        return states[:, 3::4]

    offsets = {k: optimize(simulate, k) for k in ("RJ", "RS")}
    if args.from_scratch:
        offsets["RB_standing"] = optimize(simulate, "RB")
    else:
        with np.load(ROOT/"pd_offsets.npz") as saved:
            offsets["RB_standing"] = saved["RB_standing"]
    offsets["RB"] = optimize(simulate, "RB", offsets["RB_standing"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **{k: v.astype("f") for k, v in offsets.items()})


if __name__ == "__main__":
    main()
