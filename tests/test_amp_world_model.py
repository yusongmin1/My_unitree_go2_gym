"""Regression tests for G1 recovery and force-conditioned dynamics."""

from types import SimpleNamespace

import torch

from supermimic.envs.amp_world_model import (
  AmpActor,
  AmpWorldModelEnv,
  Recovery,
  torso,
  transition_context,
)
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.models import _CudaGraphNormalization


def test_one_draw_and_exact_duration():
  rule = Recovery(125, 50, 0.8, 250, 0.5, 0.342)
  eligible = torch.tensor([True, True, False])
  count = torch.zeros(3, dtype=torch.long)
  remaining = count.clone()
  active = []
  for step in range(1, 251):
    draw = torch.tensor([0.3, 0.9 if step == 125 else 0.0, 0.0])
    count, remaining, done = rule.advance(
      count, remaining, eligible, torch.ones_like(eligible), draw
    )
    assert done.tolist() == [step == 250, step == 250, True]
    assert remaining[1:].sum() == 0
    if remaining[0] > 0:
      active.append(step)
  assert active == list(range(125, 175))
  assert count.sum() == 0


def test_recovery_clears_assist_and_rearms_timer():
  rule = Recovery(125, 50, 0.8, 250, 0.5, 0.342)
  count, remaining, done = rule.advance(
    torch.tensor([128]),
    torch.tensor([47]),
    torch.tensor([True]),
    torch.tensor([False]),
    torch.tensor([0.1]),
  )
  assert not (count.item() or remaining.item() or done.item())


def test_wm_uses_actual_force_and_previous_action_each_step():
  calls = []

  def dynamics(state, action, aux, context):
    calls.append(context.clone())
    return aux, state

  force = torch.tensor([0.0, 300.0, 100.0, 0.0, 300.0])
  context = transition_context(torch.zeros(5, 3), torch.arange(5)[:, None], force)
  WorldModelLearner._rollout(
    SimpleNamespace(dynamics=dynamics),
    torch.zeros(1, 3),
    torch.zeros(1, 5, 1),
    torch.zeros(1, 7),
    context[None],
  )
  recorded = torch.cat(calls)
  torch.testing.assert_close(recorded[:, -1] * 300, force[:-1])
  torch.testing.assert_close(recorded[:, -2], torch.arange(4).float())


def test_direct_position_action_has_no_reference_or_privileged_input():
  actor = AmpActor()
  obs = {"actor": torch.randn(8, 384)}
  action = actor(obs)
  assert action.shape == (8, 29)
  torch.testing.assert_close(action, actor({**obs, "force": torch.ones(8) * 300}))
  with torch.no_grad():
    for p in actor.parameters():
      p.zero_()
  assert torch.count_nonzero(actor(obs)) == 0


def test_g1_torso_velocity_includes_waist_yaw():
  aux = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
  state = torch.zeros(1, 68)
  state[:, 51] = 2.0
  offset = torch.tensor([-0.0039635, 0.0, 0.044])
  pos, quat, vel, angular = torso(aux, state, offset)
  torch.testing.assert_close(pos, offset[None])
  torch.testing.assert_close(quat, aux[:, 3:])
  torch.testing.assert_close(angular, torch.tensor([[0.0, 0.0, 2.0]]))
  torch.testing.assert_close(vel, torch.linalg.cross(angular, pos))


def test_imagined_states_never_update_normalization():
  norm = _CudaGraphNormalization(6).train()
  norm.update(torch.randn(8, 6))
  before = norm._mean.clone()
  norm(torch.randn(8, 4, 6) + 10)
  torch.testing.assert_close(before, norm._mean)


def test_tracking_and_recovery_rewards_are_mutually_exclusive():
  # Isolate the task terms from contacts, style, and termination cost.
  from collections import defaultdict

  wm = AmpWorldModelEnv.__new__(AmpWorldModelEnv)
  wm.recovery = Recovery(125, 50, 0.8, 250, 0.5, 0.342)
  wm.representation = SimpleNamespace(dt=0.02)
  wm.dynamics = lambda state, action, aux, ctx: (aux, state)
  wm.style = SimpleNamespace(reward=lambda q, next_q, task: task)
  wm.contact = lambda x: x.new_zeros((len(x), 5))
  wm.default_q = torch.zeros(29)
  wm.limits = torch.tensor([[-2.0, 2.0]]).expand(29, -1)
  wm.height = 0.78
  wm.height_ratio = 3.5
  wm.weights = defaultdict(
    float, track_anchor_linear_velocity=1.0, track_root_height=1.0
  )
  wm.std = dict(
    track_anchor_linear_velocity=0.5,
    track_anchor_angular_velocity=1.0,
    body_ang_vel_xy_l2=0.5,
    track_root_height=0.3,
  )
  wm.hips = [1, 2, 7, 8]
  wm.down = torch.tensor([0.0, 0.0, -1.0])
  wm.noise = torch.zeros(96)
  wm.offset = torch.zeros(3)
  wm.state = torch.zeros(6, 68)
  wm.state[:, 3] = -1
  wm.state[:, 0] = torch.tensor([0.78, 0.64, 0.78, 0.64, 0.4, 0.4])
  wm.state[1, 25] = 0.7
  wm.state[2, 4] = 0.6
  wm.aux = torch.zeros(6, 7)
  wm.aux[:, 3] = 1
  wm.pos = wm.aux[:, :3]
  wm.command = torch.zeros(6, 3)
  wm.command[3:, 0] = 0.6
  wm.static = torch.zeros(6, 1)
  wm.history = torch.zeros(6, 384)
  wm.previous = torch.zeros(6, 29)
  wm.previous[1, 0] = 1
  wm.count = torch.zeros(6, dtype=torch.long)
  wm.remaining = torch.zeros_like(wm.count)
  wm.eligible = torch.tensor([False, True, False, True, False, True])
  wm.magnitude = torch.zeros(6)
  _, reward, _ = wm.step(wm.previous.clone())
  # Only the final fallen row is actually in delayed recovery.
  tracking = torch.exp(torch.tensor(-((0.6 / 0.5) ** 2)))
  recovery = 3.5 * torch.exp(torch.tensor(-(((0.78 - 0.4) / 0.3) ** 2)))
  expected = torch.tensor([1, 1, tracking, tracking, tracking, recovery])
  torch.testing.assert_close(reward / wm.representation.dt, expected)


def test_amp_velocity_supervision_is_local_and_differentiable():
  from supermimic.representations import create_representation

  args = ("gencoord", 71, 29, 0.02, 4, torch.zeros(29), "proprio")
  rep = create_representation(*args, supervise_root_velocity=True)
  base = create_representation(*args)
  aux = torch.zeros(2, 7)
  aux[:, 3] = 1.0
  state = torch.zeros(2, 68)
  delta = torch.zeros(2, 35, requires_grad=True)
  next_aux, pred = rep.apply_prediction(aux, state, delta, 0.02)
  blocks = rep.loss_blocks(pred, next_aux)
  assert set(blocks) == set(rep.LOSS_WEIGHT_CONFIG)
  assert "root_vel" not in base.loss_blocks(pred, next_aux)
  assert "root_vel" not in base.LOSS_WEIGHT_CONFIG
  (blocks["root_vel"][:, 0] - 0.6).square().mean().backward()
  assert (delta.grad[:, 0] < 0).all()
  assert torch.count_nonzero(delta.grad[:, 1:]) == 0
