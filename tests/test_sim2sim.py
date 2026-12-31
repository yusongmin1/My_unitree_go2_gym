"""AMP G1 deployment contract and optional local asset integration."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from supermimic.scripts.sim2sim_gamepad import Controls, stick_command
from supermimic.sim2sim import (
  G1Sim2Sim,
  checkpoint_policy,
  motor_torque,
  onnx_policy,
)


def test_amp_stick_signs_deadzone_and_independent_axes():
  assert stick_command(0.1, -0.1, 0, 3.5, 0.15) == (0, 0, 0)
  assert stick_command(-1, -1, -1, 3.5, 0.15) == (3.5, 0.5, 1.57)
  assert stick_command(0, 1, 0, 3.5, 0.15) == (-1.5, 0, 0)
  assert stick_command(1, 0, 1, 0.5, 0.15) == (0, -0.5, -1.57)
  assert stick_command(0.575, -0.575, 0.575, 3.5, 0.15) == pytest.approx(
    (1.75, -0.25, -0.785)
  )


def test_continuous_gamepad_keyboard_and_mouse(monkeypatch):
  monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
  pg = pytest.importorskip("pygame")
  axes = [0.0, 0.0, 0.0, 0.0]
  buttons = set()
  pad = SimpleNamespace(
    init=lambda: None,
    get_name=lambda: "test",
    get_numaxes=lambda: 4,
    get_axis=axes.__getitem__,
    get_numhats=lambda: 0,
    get_numbuttons=lambda: 8,
    get_button=buttons.__contains__,
  )
  monkeypatch.setattr(pg.joystick, "get_count", lambda: 1)
  monkeypatch.setattr(pg.joystick, "Joystick", lambda i: pad)
  args = SimpleNamespace(
    deadzone=0.15,
    max_speed=1.0,
    lateral_axis=0,
    forward_axis=1,
    yaw_axis=3,
    ramp_time=0.0,
    virtual_pad=True,
  )
  ctrl = Controls(args)
  try:
    for fraction in [*np.linspace(0, 1, 101), 0.43, 0.43, 0.1, 0.82]:
      axes[1] = -(0.15 + 0.85 * fraction)
      assert ctrl.poll()[0][0] == pytest.approx(fraction)
    buttons.add(7)
    assert ctrl.poll()[0][0] == pytest.approx(1.5 * 0.82)
    buttons.clear()
    ctrl.cap = 1.0
    axes[1] = 0
    assert ctrl.poll()[0][0] == 0
    ctrl.ramp_step = 0.05
    axes[1] = -1
    assert ctrl.poll()[0][0] == pytest.approx(0.05)
    ctrl.ramp_step = 0
    axes[1] = 0
    ctrl.poll()
    keys = {k: 0 for k in (pg.K_d, pg.K_a, pg.K_s, pg.K_w, pg.K_e, pg.K_q)}
    monkeypatch.setattr(pg.key, "get_pressed", lambda: keys)
    keys[pg.K_w] = 1
    assert [ctrl.poll()[0][0] for _ in range(3)] == pytest.approx([0.02, 0.04, 0.06])
    keys[pg.K_w] = 0
    assert ctrl.poll()[0][0] == 0
    monkeypatch.setattr(pg.mouse, "get_pressed", lambda: (1, 0, 0))
    monkeypatch.setattr(
      pg.mouse, "get_pos", lambda: (ctrl.slider.centerx + 125, ctrl.slider.centery)
    )
    for _ in range(20):
      cmd, *_ = ctrl.poll()
    assert cmd[0] == pytest.approx(125 / 249)
  finally:
    pg.quit()


def test_motor_curve_and_friction():
  p = dict(
    joint_stiffness=100.0,
    joint_damping=1.0,
    X1=2.0,
    X2=4.0,
    Y1=10.0,
    Y2=20.0,
    effort_limit=19.0,
    Fs=0.5,
    Fd=0.1,
    Va=0.01,
  )
  dq = np.array([1.0, -1.0, 3.0, -3.0, 4.0, 0.0])
  tau = motor_torque(p, np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.01]), np.zeros(6), dq)
  np.testing.assert_allclose(tau, [9.4, 19.0, 4.2, 10.3, -0.9, 1.0])


def test_pt_onnx_sim_history_and_reset(tmp_path):
  root = Path(
    os.getenv("AMP_MJLAB_ROOT", "~/lab/CodeGeeXProjects/AMP_mjlab")
  ).expanduser()
  scene = root / "src/assets/robots/unitree_g1/xmls/scene_g1.xml"
  if not scene.exists():
    pytest.skip("Local AMP_mjlab assets required")
  pytest.importorskip("onnxruntime")
  pytest.importorskip("onnx")
  import torch

  from supermimic.envs.amp_world_model import AmpActor

  path = tmp_path / "actor.pt"
  export = tmp_path / "policy.onnx"
  actor = AmpActor().eval()
  torch.save({"actor": actor.state_dict()}, path)
  torch_policy = checkpoint_policy(path, root, export)
  onnx = onnx_policy(export, tmp_path)
  assert torch_policy[1] == onnx[1]
  for key, param in torch_policy[2].items():
    np.testing.assert_allclose(onnx[2][key], param)
  obs = np.random.default_rng(123).normal(size=(1, 384)).astype(np.float32)
  expected = actor({"actor": torch.from_numpy(obs)}).detach().numpy()[0]
  for predict, _, _ in (torch_policy, onnx):
    np.testing.assert_allclose(predict(obs), expected, atol=1e-5)
  sim = G1Sim2Sim(scene, onnx, delay=True)
  sim.command[0] = 0.6
  sim.step()
  assert sim.data.time == pytest.approx(0.02)
  np.testing.assert_allclose(sim.history[:, 6], 0.6)
  assert np.count_nonzero(sim.history[:, -29:]) == 0
  previous = sim.action.copy()
  sim.step()
  np.testing.assert_array_equal(sim.history[-1, -29:], previous)
  xy = sim.data.qpos[:2].copy()
  history = sim.history.copy()
  targets = sim.targets.copy()
  previous = sim.action.copy()
  sim.fall(root)
  assert sim.fallen
  assert sim.data.time == pytest.approx(0.04)
  np.testing.assert_array_equal(sim.data.qpos[:2], xy)
  np.testing.assert_array_equal(sim.history, history)
  np.testing.assert_array_equal(sim.targets, targets)
  sim.step()
  np.testing.assert_array_equal(sim.history[-1, -29:], previous)
  for _ in range(300):
    sim.step()
  assert sim.data.time == pytest.approx(6.06)
  sim.reset()
  assert not sim.fallen
  assert not sim.action.any()
  assert not sim.history[:, -29:].any()
  assert sim.data.time == 0
  sim.reset(recovery_root=root)
  assert sim.data.qpos[2] < 0.4
