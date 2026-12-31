"""Tests for WorldModelEnv."""

from __future__ import annotations

import torch

from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.representations import GenCoordRepresentation
from supermimic.tasks.env_cfgs import gencoord_env_cfg
from supermimic.tasks.task_spec import make_motion_task
from tests.conftest import (
  ACTION_DIM,
  MOTION_GOAL_DIM,
  VELOCITY_GOAL_DIM,
  identity_aux,
  make_actor_specs,
  make_mock_buffer,
  make_mock_command_env,
  make_mock_dynamics,
  make_mock_wm_representation,
)

SOFTNESS = 0.02
BATCH = 8


def _make_env(history_length: int = 1) -> WorldModelEnv:
  wm = WorldModelEnv(
    dynamics=make_mock_dynamics(),
    representation=make_mock_wm_representation(BATCH),
    env=make_mock_command_env(),
    task_specs=make_actor_specs(),
    history_length=history_length,
    termination_softness=SOFTNESS,
  )
  wm._reward = lambda *args: torch.zeros(BATCH)
  return wm


class TestWorldModelEnv:
  def test_reset_obs_has_per_task_goals(self):
    env = _make_env()
    obs = env.reset(sample_start(make_mock_buffer(), 1, BATCH))
    assert torch.equal(obs["history"], env._latest_sensor.unsqueeze(1))
    assert "critic" in obs.keys()
    assert obs["goal_motion"].shape == (BATCH, MOTION_GOAL_DIM)
    assert obs["goal_velocity"].shape == (BATCH, VELOCITY_GOAL_DIM)

  def test_step_advances_motion_times(self):
    env = _make_env()
    env.reset(sample_start(make_mock_buffer(), 1, BATCH))
    times_before = env.motion_times.clone()
    env.step(torch.zeros(BATCH, ACTION_DIM))
    assert (env.motion_times == times_before + 1).all()


class TestHistoryRing:
  H = 4

  def test_reset_seeds_past_from_causal_window(self):
    env = _make_env(history_length=self.H)
    obs = env.reset(sample_start(make_mock_buffer(), self.H, BATCH))
    history = obs["history"]
    assert history.shape == (BATCH, self.H, env._latest_sensor.shape[-1])
    # Past slots hold the sampled window's real predecessors (frame k == k);
    # the newest slot is the freshly synthesized sensor of the init state.
    for k in range(self.H - 1):
      assert torch.allclose(history[:, k], torch.full_like(history[:, k], float(k)))
    assert torch.equal(history[:, -1], env._latest_sensor)

  def test_reset_noises_seeds_and_shares_padding(self):
    """Warm-start predecessors are noised; clamp-padded slots (before the
    episode start) share ONE noise realization, as the collection ring does."""
    env = _make_env(history_length=self.H)
    env.representation.add_proprio_noise.side_effect = lambda x: x + torch.rand_like(x)
    start = sample_start(make_mock_buffer(), self.H, BATCH)
    clean = start["sensor_window"]  # frame k holds k
    start["pad_mask"][:, :2] = True  # slots 0,1 clamp-pad
    history = env.reset(start)["history"]
    # The padded slots carry the SAME noised realization of the oldest real frame.
    assert torch.equal(history[:, 0], history[:, 1])
    assert torch.equal(history[:, 0], history[:, 2])
    # ...and they are noised, not the clean buffer value.
    assert not torch.allclose(history[:, 0], clean[:, 2])

  def test_step_shifts_and_appends_fresh_frame(self):
    env = _make_env(history_length=self.H)
    old = env.reset(sample_start(make_mock_buffer(), self.H, BATCH))
    obs = env.step(torch.zeros(BATCH, ACTION_DIM))[0]
    # Drop-oldest / append-newest: new[:, :-1] == old[:, 1:].
    assert torch.allclose(obs["history"][:, :-1], old["history"][:, 1:])
    assert torch.equal(obs["history"][:, -1], env._latest_sensor)

  def test_past_frames_keep_autograd_graph(self):
    """Backward through a PAST history slot must reach the action that produced
    it: rolled-off frames keep their autograd graph (a detach on the ring
    append would sever this)."""
    env = _make_env(history_length=self.H)
    env.reset(sample_start(make_mock_buffer(), self.H, BATCH))
    D = env._latest_sensor.shape[-1]
    env.representation.synth_actor_sensor.side_effect = lambda rs, js, a, ctx, noisy: (
      a.sum(-1, keepdim=True).expand(-1, D) * 2.0
    )

    a1 = torch.randn(BATCH, ACTION_DIM, requires_grad=True)
    env.step(a1)  # synthesizes the sensor that depends on a1
    obs = env.step(torch.zeros(BATCH, ACTION_DIM))[0]  # rolls it into a past slot

    obs["history"][:, -2].sum().backward()
    assert a1.grad is not None
    assert torch.allclose(a1.grad, torch.full_like(a1, 2.0 * D))


class TestRepresentationApiContract:
  """Pin the real representation's goal API that the env and motion
  TaskSpec call, against a non-mocked representation.
  """

  def test_sim_goal_group_is_reference_origin_goal(self):
    env = make_mock_command_env().unwrapped
    command = env.command_manager.get_term.return_value
    motion = command.motion
    motion.root_pos_w = torch.randn(10, 3)
    motion.root_quat_w = torch.nn.functional.normalize(torch.randn(10, 4), dim=-1)
    command.time_steps = torch.tensor([0, 4, 9])
    aux = torch.cat([torch.randn(3, 3), motion.root_quat_w[[7, 2, 5]]], dim=-1)
    command.robot_anchor_quat_w = aux[:, 3:7]
    terms = gencoord_env_cfg().observations["goal"].terms
    sim_goal = torch.cat([term.func(env) for term in terms.values()], dim=-1)
    goal = GenCoordRepresentation(29, torch.zeros(29)).compute_goal(
      motion, command.time_steps, aux, "reference"
    )
    torch.testing.assert_close(sim_goal, goal)
    assert not terms["motion_anchor_pos_ref"].func(env)[:, :3].any()

  def test_env_update_goals_against_real_representation(self):
    """Drive the env -> rep call path with a REAL representation: a wrong
    method name or swapped arg order would error/NaN here, where the mocked
    env tests cannot catch it.
    """
    rep = GenCoordRepresentation(29, torch.zeros(29))
    env = WorldModelEnv(
      dynamics=make_mock_dynamics(),
      representation=rep,
      env=make_mock_command_env(),
      task_specs=[make_motion_task(rep, num_goals=87)],
      history_length=1,
      termination_softness=SOFTNESS,
    )
    env.aux_state = identity_aux(BATCH)
    env.motion_times = torch.zeros(BATCH, dtype=torch.long)
    env._update_goal()
    assert torch.isfinite(env._critic_goal).all()
    assert torch.isfinite(env._task_goal_obs["motion"]).all()
