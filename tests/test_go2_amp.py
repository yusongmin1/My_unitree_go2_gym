"""Go2 TO selection, speed bounds, recovery progression and deployment."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.envs.amp_world_model import AmpActor
from supermimic.envs.go2_amp import (
  Go2Curriculum,
  MotionBank,
  recovery_score,
  walk_focus,
)
from supermimic.go2 import JOINTS, LIMITS, load_clips
from supermimic.scripts.sim2sim_gamepad import parse_args, stick_command
from supermimic.sim2sim import Go2Sim2Sim, checkpoint_policy, onnx_policy


def test_to_frames_order_and_filter(tmp_path):
  frames = np.zeros((3, 49))
  frames[:, 5:7] = np.sqrt(0.5)
  frames[:, 7:19] = np.arange(12)
  frames[:, 37:] = np.arange(12) + 12
  frames[:, 32] = 0.6
  payload = dict(FrameDuration=0.02, MotionWeight=0.5, Frames=frames.tolist())
  path = tmp_path / "go2_trot_forward_v0.6.txt"
  path.write_text(json.dumps(payload))
  for excluded in (
    "go2_hop_forward_v0.6.txt",
    "m20_trot_forward_v0.6.txt",
    "go2_bound_v1.0.txt",
  ):
    (tmp_path / excluded).write_text("must not read")
  [(name, weight, cmd, state)] = load_clips(tmp_path, JOINTS[::-1])
  assert name == path.name and weight == 0.5
  np.testing.assert_allclose(cmd, [0.6, 0, 0], atol=1e-6)
  np.testing.assert_allclose(state[0, 3:7], [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
  np.testing.assert_equal(state[0, 13:25], np.arange(12)[::-1])
  np.testing.assert_equal(state[0, 25:], np.arange(12)[::-1] + 12)
  path.write_text(json.dumps({**payload, "FrameDuration": 0.04}))
  with pytest.raises(ValueError, match="50 Hz"):
    load_clips(tmp_path, JOINTS)


def test_go2_bank_only_supported_commands_and_no_wraparound():
  directory = Path(os.getenv("GO2_TO_DATASETS", "~/TO/datasets")).expanduser()
  if not directory.exists():
    pytest.skip("requires local TO dataset")
  bank = MotionBank(directory, JOINTS, "cpu")
  assert all(name.startswith(("go2_trot_", "go2_stand_")) for name in bank.names)
  torch.manual_seed(120)
  cmd = bank.commands(16384)
  assert (cmd.abs() <= bank.limits).all()
  assert (cmd.amax(0) > 0.97 * bank.limits).all()
  assert (cmd.amin(0) < -0.97 * bank.limits).all()
  assert not ((cmd[:, 1] != 0) & (cmd[:, 2] != 0)).any()
  assert (cmd == 0).all(1).any()
  ids = bank.sample(10000)
  idx = bank.frame_indices(ids)
  assert (idx >= bank.offset[ids]).all()
  assert (idx + 1 < bank.offset[ids] + bank.length[ids]).all()
  assert bank.expert(5).shape == (5, 48)


def test_go2_walk_starts_match_heading_and_leave_other_commands_available(tmp_path):
  # The robot faces world +Y. Its forward command must still be along body +X.
  frames = np.zeros((4, 49))
  frames[:, 2] = 0.28
  frames[:, 5:7] = np.sqrt(0.5)
  for name, speed in (("forward", [0.2, 0.65, 0.75, 0.8]), ("backward", [-0.6] * 4)):
    frames[:, 32] = speed
    payload = dict(FrameDuration=0.02, MotionWeight=1.0, Frames=frames.tolist())
    (tmp_path / f"go2_trot_{name}_v0.6.txt").write_text(json.dumps(payload))
  bank = MotionBank(tmp_path, JOINTS, "cpu")
  torch.manual_seed(52)
  mask = torch.arange(512) % 2 == 0
  starts, cmd = bank.starts(mask)
  torch.testing.assert_close(cmd[mask, 0], starts[mask, 8])
  assert (cmd[mask, 0] >= 0.64).all() and (cmd[mask, 1:] == 0).all()
  assert (cmd[~mask, 0] < 0).any()
  assert [walk_focus(r) for r in (0, 0.1, 0.2, 0.4, 1)] == [1, 0.5, 0, 0, 0]
  vx = bank.commands(8192, focus=1)[:, 0]
  assert ((vx >= 0.35) & (vx <= 0.85)).float().mean() > 0.55
  assert (vx == 0).any() and vx.min() < -1.9 and vx.max() > 1.9


def test_go2_recovery_gate_and_form():
  c = Go2Curriculum()
  ok = {"stand": 0.8, "walk": 0.7}
  assert c.force(100000) == 0
  assert not c.observe(ok, 2000)
  assert not c.observe({"stand": 1.0, "walk": 0.0}, 4000)
  for i in range(4):
    assert not c.observe(ok, 6000 + i * 4000)
    assert c.observe(ok, 8000 + i * 4000)
    assert c.stage.recovery == (i + 1) / 10
  assert not c.observe(ok, 24000)
  assert c.force(8000) == 80 and c.force(20000) == 70 and c.force(104000) == 0
  scores = recovery_score(
    torch.tensor([0.1, 0.1, 0.278]), torch.tensor([1.0, 0.0, -1.0])
  )
  assert scores[0] < scores[1] < scores[2] == 0


def test_go2_stick_limits():
  assert stick_command(-1, -1, -1, 2, task="go2") == LIMITS
  assert stick_command(1, 1, 1, 2, task="go2") == (-2, -1, -2)
  assert stick_command(0.575, -0.575, -0.575, 2, 0.15, task="go2") == pytest.approx(
    (1, -0.5, 1)
  )


def test_go2_mujoco_pt_onnx_and_continuous_fall(tmp_path):
  root = Path(
    os.getenv("AMP_MJLAB_ROOT", "~/lab/CodeGeeXProjects/AMP_mjlab")
  ).expanduser()
  if not (root / "src/assets/robots/unitree_go2/xmls/scene_go2.xml").exists():
    pytest.skip("requires local AMP_mjlab assets")
  pytest.importorskip("onnx")
  pytest.importorskip("onnxruntime")
  pt = tmp_path / "go2.pt"
  dst = tmp_path / "go2.onnx"
  torch.save({"actor": AmpActor(12).state_dict(), "args": {"task": "go2"}}, pt)
  opts = ["--task", "go2", "--amp-root", str(root), "--policy", str(pt)]
  args = parse_args(opts)
  assert args.max_speed == 2 and args.initial_height == 0.278
  with pytest.raises(SystemExit):
    parse_args([*opts, "--command", "0", "1.01", "0"])
  with pytest.raises(ValueError, match="checkpoint"):
    checkpoint_policy(pt, root)
  policy = checkpoint_policy(pt, root, dst, task="go2")
  ort = onnx_policy(dst, tmp_path, task="go2")
  obs = np.random.default_rng(5).normal(size=(1, 180)).astype(np.float32)
  np.testing.assert_allclose(ort[0](obs), policy[0](obs), atol=1e-5)
  sim = Go2Sim2Sim(args.xml, ort, delay=True)
  assert not sim.fallen
  assert sim.model.nu == 12 and sim.history.shape == (4, 45)
  sim.command[:] = (0.3, -0.2, 0.8)
  sim.step()
  np.testing.assert_allclose(sim.history[-1, 6:9], sim.command)
  last = sim.action.copy()
  sim.fall(root)
  assert sim.fallen
  sim.step()
  np.testing.assert_allclose(sim.history[-1, -12:], last)
  for _ in range(260):
    sim.step()
  assert sim.data.time == pytest.approx(5.24)
  sim.reset()
  assert sim.data.time == 0 and not sim.fallen
