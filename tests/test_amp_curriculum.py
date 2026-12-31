"""The locomotion gates cannot be bypassed by time or world-model reward."""

from dataclasses import asdict
from types import SimpleNamespace

import torch

from supermimic.runners.amp_curriculum import Curriculum, probe_locomotion


def test_progression_requires_sustained_success_and_rechecks_prior_skills():
  c = Curriculum()
  success = dict(stand=0.9, walk=0.8, run=0.7)
  for i, name in enumerate(("stand", "walk", "run")):
    assert c.stage.recovery == 0 and c.force(999999) == 0
    assert not c.observe(success, 100)
    assert not c.observe({**success, name: 0.0}, 200)
    assert c.streak == 0
    assert not c.observe(success, 300)
    assert c.observe(success, (i + 1) * 20000)
  assert c.stage.recovery == 0.1
  assert c.recovery_start == 60000
  assert c.force(60000) == 300 and c.force(71999) == 300 and c.force(72000) == 280
  assert not c.observe({**success, "stand": 0.1}, 81000)
  assert not c.observe(success, 82000)
  resumed = Curriculum(**asdict(c))
  assert resumed.observe(success, 84000)
  assert resumed.stage.recovery == 0.2
  for ratio in (0.3, 0.4):
    assert not resumed.observe(success, 86000)
    assert resumed.observe(success, 88000)
    assert resumed.stage.recovery == ratio
  assert not resumed.observe(success, 100000)
  assert resumed.recovery_start == 60000 and resumed.force(240000) == 0


def test_probe_rejects_resets_transient_falls_and_lateral_drift():
  target = torch.tensor([0.0, 0.6, 2.0] * 2)
  velocity = torch.zeros(6, 3)
  velocity[:, 0] = target
  velocity[2, 1] = 0.8
  data = SimpleNamespace(
    root_link_lin_vel_b=velocity,
    root_link_pos_w=torch.zeros(6, 3),
    projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(6, 1),
  )

  class Scene(dict):
    env_origins = torch.zeros(6, 3)

  def step(k):
    done = torch.zeros(6, dtype=torch.bool)
    data.root_link_pos_w[:, 2] = 0.78
    if k == 0:
      done[0] = True
      data.root_link_pos_w[1, 2] = 0.4
    return k + 1, None, done, torch.zeros_like(done), {}

  env = SimpleNamespace(
    num_envs=6,
    step_dt=0.1,
    device="cpu",
    reset=lambda: (0, {}),
    step=step,
    scene=Scene(robot=SimpleNamespace(data=data)),
    command_manager=SimpleNamespace(get_command=lambda _: target[:, None]),
  )
  assert probe_locomotion(env, torch.nn.Identity()) == dict(
    stand=0.5, walk=0.5, run=0.5
  )


def test_forward_motion_pools_use_heading_and_exclude_fallen_or_sideways_frames():
  from supermimic.runners.amp_curriculum import motion_pools

  quat = torch.tensor([[1.0, 0, 0, 0]]).repeat(6, 1)
  quat[1] = torch.tensor([0.0, 0, 0, 1.0])  # heading pi
  pos = torch.zeros(6, 3)
  pos[:, 2] = 0.78
  pos[2, 2] = 0.4
  vel = torch.tensor(
    [[0.6, 0, 0], [-2.0, 0, 0], [0.6, 0, 0], [0.6, 0.6, 0], [-0.6, 0, 0], [0, 0, 0]]
  )
  pools = motion_pools(
    dict(root_quat=quat, root_pos=pos, root_lin_vel=vel, index=torch.arange(6))
  )
  assert pools["walk"]["index"].tolist() == [0]
  assert pools["run"]["index"].tolist() == [1]


def test_short_motion_episodes_never_truncate_recovery():
  from supermimic.runners.amp_curriculum import motion_timeout, short_rollouts

  rank = torch.randperm(2048)
  short = short_rollouts(rank, 2048)
  assert short.sum() == 512
  assert not short[rank < int(2048 * 0.4)].any()
  env = SimpleNamespace(
    amp_horizon=torch.where(short, 64, 1000),
    episode_length_buf=torch.full_like(rank, 64),
  )
  assert torch.equal(motion_timeout(env), short)
  env.episode_length_buf.fill_(1000)
  assert motion_timeout(env).all()
