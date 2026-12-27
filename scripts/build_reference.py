"""Build go2_stand/motions/stand_reference.npz from TO trot clips and AnyFlip stance transitions.

Quadruped gait: every steady TO trot cycle is resampled on the training phase (0 = FL/RR
lift-off) and fitted per phase bin as q = A0 + vx Ax + vy Ay + wz Aw, using measured
heading-frame base velocities. Stance changes: the moving segment of the AnyFlip Go2 clips
Q2H/H2Q (rear support) and Q2F/F2Q (front support), stored from quadruped to biped.
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BINS = 25
FPS = 50.


def trot_cycles(path):
    d = np.loadtxt(path)
    pos, quat, q, contact = d[:, 1:4], d[:, 4:8], d[:, 8:20], d[:, 44:48]
    w, x, y, z = quat.T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    planar = np.gradient(pos[:, :2], 1 / FPS, axis=0)
    c, s = np.cos(yaw), np.sin(yaw)
    velocity = np.stack((c * planar[:, 0] + s * planar[:, 1], -s * planar[:, 0] + c * planar[:, 1],
                         np.gradient(yaw, 1 / FPS)), 1)
    lift = np.flatnonzero((contact[:-1, 0] == 1) & (contact[1:, 0] == 0)) + 1
    # Skip the start-up and settle interpolation of the TO export.
    bins, counts = np.zeros((BINS, 12)), np.zeros(BINS)
    for a, b in zip(lift[1:-2], lift[2:-1]):
        for k in range(a, b):
            x = (k - a) / (b - a) * BINS
            i, f = int(x), x - int(x)
            bins[i] += (1 - f) * q[k]
            counts[i] += 1 - f
            bins[(i + 1) % BINS] += f * q[k]
            counts[(i + 1) % BINS] += f
    steady = slice(lift[1], lift[-2])
    return (bins / counts[:, None], velocity[steady].mean(0), pos[steady, 2].mean(),
            np.diff(lift[1:-1]).mean() / FPS, 1 - contact[steady, 0].mean())


def stance_path(clip):
    with np.load(clip) as f:
        q, root, quat = f["joint_pos"], f["root_pos"], f["root_quat_wxyz"]
        if f["fps"].item() != FPS:
            raise ValueError(f"{clip}: expected {FPS:.0f} Hz")
    moving = np.flatnonzero(np.abs(np.diff(q, axis=0)).max(1) > 1e-3)
    segment = slice(moving[0], moving[-1] + 2)
    w, x, y, z = quat[segment].T
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return q[segment], pitch, root[segment, 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--to", type=Path, default=Path("/home/zju/TO/trajectories"))
    parser.add_argument("--anyflip", type=Path,
                        default=Path("/home/zju/Downloads/anymotion-main/outputs/anyflip/motions/go2"))
    parser.add_argument("--output", type=Path, default=ROOT / "go2_stand/motions/stand_reference.npz")
    args = parser.parse_args()

    clips = sorted(args.to.glob("go2_trot_*_v*.txt"))
    if not clips:
        raise FileNotFoundError(f"No go2_trot_*_v*.txt under {args.to}")
    cycles, velocities, heights, periods, swings = zip(*(trot_cycles(p) for p in clips))
    design = np.concatenate((np.ones((len(clips), 1)), np.array(velocities)), 1)
    targets = np.stack(cycles).reshape(len(clips), -1)
    coef, residual, *_ = np.linalg.lstsq(design, targets, rcond=None)
    gait = coef.reshape(4, BINS, 12)
    quad = gait[0].mean(0)
    quad[::3] = 0.
    fit = design @ coef - targets
    print(f"{len(clips)} TO clips, {1 / np.mean(periods):.3f} Hz, swing {np.mean(swings):.3f}, "
          f"gait fit RMS {np.sqrt((fit ** 2).mean()):.4f} rad, max {np.abs(fit).max():.3f} rad")

    paths = {}
    for side, (up, down) in {"rear": ("Q2H", "H2Q"), "front": ("Q2F", "F2Q")}.items():
        q_up, pitch_up, z_up = stance_path(args.anyflip / f"{up}.npz")
        q_down, pitch_down, z_down = stance_path(args.anyflip / f"{down}.npz")
        if len(q_up) != len(q_down):
            raise ValueError(f"{up} and {down} have different lengths")
        # Index 0 is the quadruped end, index -1 the biped end, for both directions.
        q = np.stack((q_up, q_down[::-1]))
        q[..., ::3] = 0.
        paths[side] = (q, np.stack((pitch_up, pitch_down[::-1])), np.stack((z_up, z_down[::-1])))
        print(f"{side}: {up}/{down}, {len(q_up)} frames ({(len(q_up) - 1) / FPS:.2f} s), "
              f"biped pitch {np.degrees(pitch_up[-1]):+.1f} deg, height {z_up[-1]:.3f} m")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output,
             gait=gait.astype(np.float32), quad=quad.astype(np.float32),
             quad_height=np.float32(np.mean(heights)),
             stance_q=np.stack((paths["rear"][0], paths["front"][0])).astype(np.float32),
             stance_pitch=np.stack((paths["rear"][1], paths["front"][1])).astype(np.float32),
             stance_height=np.stack((paths["rear"][2], paths["front"][2])).astype(np.float32),
             transition_s=np.float32((len(paths["rear"][0][0]) - 1) / FPS),
             frequency=np.float32(1 / np.mean(periods)), swing=np.float32(np.mean(swings)),
             sources=np.array([str(p) for p in clips]
                              + [str(args.anyflip / f"{n}.npz") for n in ("Q2H", "H2Q", "Q2F", "F2Q")]))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
