"""Go2 TO motion format, command limits and static recovery poses."""

from __future__ import annotations

import json
import re
from pathlib import Path

import mujoco as mj
import numpy as np

LIMITS = (2.0, 1.0, 2.0)
HEIGHT = 0.278
MIN_HEIGHT = 0.12
JOINTS = tuple(
  f"{leg}_{joint}_joint"
  for leg in ("FL", "FR", "RL", "RR")
  for joint in ("hip", "thigh", "calf")
)
# Only the default AMP export. Never scan TO/trajectories or other robots.
CLIP = re.compile(
  r"go2_(?:stand_2s|trot_(?:(?:forward|backward)(?:_left|_right)?|"
  r"(?:spin_|turn_)?(?:left|right))_v\d+\.\d+)\.txt"
)


def joint_order(names):
  if len(names) != 12 or set(names) != set(JOINTS):
    raise ValueError(f"Unexpected Go2 joint names {names}")
  return [JOINTS.index(n) for n in names]


def load_clips(directory, names):
  """Read 50 Hz world-frame velocities, and map TO xyzw/leg order to mjlab."""
  order = joint_order(names)
  clips = []
  for path in sorted(Path(directory).glob("go2_*.txt")):
    if not CLIP.fullmatch(path.name):
      continue
    data = json.loads(path.read_text())
    frames = np.asarray(data["Frames"], dtype=np.float32)
    weight = float(data["MotionWeight"])
    if (
      frames.ndim != 2
      or frames.shape[1] != 49
      or len(frames) < 2
      or not np.isfinite(frames).all()
      or not np.isclose(data["FrameDuration"], 0.02)
      or not 0 < weight < np.inf
    ):
      raise ValueError(f"Invalid 50 Hz Go2 AMP clip {path}")
    quat = frames[:, [6, 3, 4, 5]]
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    if not np.allclose(norm, 1, atol=1e-3):
      raise ValueError(f"Invalid quaternions in {path}")
    quat /= norm
    w, x, y, z = quat.T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    vx, vy = frames[:, 31:33].T
    # Preserve each clip's direction in the heading frame, ignoring tiny drift.
    cmd = np.array(
      [
        (vx * np.cos(yaw) + vy * np.sin(yaw)).mean(),
        (vy * np.cos(yaw) - vx * np.sin(yaw)).mean(),
        frames[:, 36].mean(),
      ]
    )
    cmd[np.abs(cmd) < 0.05] = 0
    state = np.column_stack(
      (
        frames[:, :3],
        quat,
        frames[:, 31:37],
        frames[:, 7:19][:, order],
        frames[:, 37:49][:, order],
      )
    )
    clips.append((path.name, weight, cmd, state))
  if not clips or not any(np.any(c[2]) for c in clips):
    raise ValueError(f"No default Go2 AMP trot data in {directory}")
  return clips


def fallen_poses(xml, names, seed, count=256):
  """Place folded legs and trunk just above the floor, without a get-up demo."""
  model = mj.MjModel.from_xml_path(str(xml))
  data = mj.MjData(model)
  floor = model.geom("floor").id
  rng = np.random.default_rng(seed)
  qids = [model.joint(n).qposadr[0] for n in names]
  order = joint_order(names)
  poses = []
  for _ in range(count):
    roll = rng.choice([-1, 1]) * rng.uniform(1.4, 3.14)
    quat = np.empty(4)
    mj.mju_euler2Quat(quat, np.array([roll, rng.uniform(-0.25, 0.25), 0.0]), "xyz")
    q = rng.uniform([-0.3, 0.85, -2.5], [0.3, 1.35, -1.9], (4, 3)).flatten()[order]
    data.qpos[3:7] = quat
    data.qpos[qids] = q
    data.qpos[2] = 0
    mj.mj_forward(model, data)
    depth = min(c.dist for c in data.contact if floor in c.geom)
    poses.append(np.r_[0.005 - depth, quat, q])
  return np.asarray(poses, dtype=np.float32)
