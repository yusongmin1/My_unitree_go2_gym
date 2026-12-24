import math
import unittest

import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from go2_wtw import TASK, OFFSETS, LEGS, FRAME, HISTORY
from go2_wtw.command import foot_phase, contact_probability, VelocityGrid
from go2_wtw.learning import Actor
from go2_wtw.objectives import compose
from go2_wtw.robot import spec


class TestMoB(unittest.TestCase):
    def test_support_order(self):
        p = foot_phase(torch.full((4,), .25), torch.tensor(OFFSETS))
        pronk, trot, bound, pace = p < .5
        self.assertTrue(pronk.all())
        for mask, pair in ((trot, ("FR", "RL")), (bound, ("RL", "RR")), (pace, ("FR", "RR"))):
            stance = tuple(leg for leg, down in zip(LEGS, mask) if down)
            self.assertEqual(stance, pair)
        self.assertTrue(torch.equal((p+.5) % 1. < .5, ~(p < .5)))

    def test_schedule(self):
        p = torch.linspace(0., 1., 501)
        c = contact_probability(p)
        self.assertAlmostEqual(c[0].item(), c[-1].item(), places=5)
        self.assertTrue(torch.allclose(c[:251] + c[250:], torch.ones(251), atol=1e-5))
        self.assertGreater(c[125], .99)
        self.assertLess(c[375], .01)
        phase = foot_phase(torch.tensor([.9]), torch.tensor([[.25, 0., 0.]]))
        torch.testing.assert_close(phase, torch.tensor([[.15, .9, .9, .15]]))

    def test_curriculum(self):
        grid = VelocityGrid("cpu")
        gait = torch.randint(4, (1024,))
        cell, x, yaw = grid.sample(gait, torch.rand(len(gait), 3))
        self.assertTrue((x.abs() <= 1).all() and (yaw.abs() <= 1).all())
        self.assertTrue((cell // 240 == gait).all())
        initial = grid.weights.clone()
        index = torch.tensor([4*20+8])
        grid.promote(index, torch.zeros(1, 4), torch.tensor([100]), torch.tensor([True]))
        self.assertTrue(torch.equal(grid.weights, initial))
        grid.promote(index, torch.full((1, 4), 100.), torch.tensor([100]), torch.tensor([True]))
        self.assertGreater(grid.weights[0, 3, 7], 0)
        self.assertTrue(torch.equal(grid.weights[1:], initial[1:]))

    def test_policy(self):
        history = torch.randn(3, HISTORY * FRAME)
        obs = {"actor": history, "critic": torch.randn(3, 66)}
        actor = Actor(obs, {"actor": ["actor"]}, "actor", 12, hidden_dims=[32, 16])
        acts = actor(obs)
        self.assertEqual(acts.shape, (3, 12))
        torch.testing.assert_close(acts, actor({"actor": history}))
        acts.sum().backward()
        self.assertTrue(all(p.grad is None for p in actor.estimator.parameters()))
        self.assertEqual(actor.estimator(history).shape, (3, 4))

    def test_reward(self):
        result = compose(torch.ones(3), torch.tensor([0., 1., 2.]), .02)
        self.assertTrue((result > 0).all())
        self.assertAlmostEqual(result[1].item(), math.exp(-1), places=6)
        self.assertTrue((result.diff() < 0).all())

    def test_task_and_asset(self):
        cfg = load_env_cfg(TASK)
        self.assertEqual(cfg.scene.num_envs, 4096)
        self.assertEqual(load_env_cfg(TASK, play=True).scene.num_envs, 1)
        self.assertEqual(load_rl_cfg(TASK).num_steps_per_env, 21)
        m = spec().compile()
        self.assertEqual(m.nv, 18)
        self.assertEqual([m.joint(i).name for i in range(1, 13)],
                         [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")])
        for leg in LEGS:
            self.assertAlmostEqual(m.geom(leg+"_foot_collision").size[0], .022)


if __name__ == "__main__":
    unittest.main()
