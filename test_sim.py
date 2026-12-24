"""Short GPU integration test, independent of the long training job."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from go2_wtw import TASK, LEGS, FRAME, HISTORY
from go2_wtw.learning import Runner
from go2_wtw.objectives import privileged


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for mjlab")
class TestEnvironment(unittest.TestCase):
    def test_rollout_and_resume(self):
        cfg = load_env_cfg(TASK)
        cfg.scene.num_envs = 32
        cfg.seed = 17
        base = ManagerBasedRlEnv(cfg, device="cuda:0")
        agent = load_rl_cfg(TASK)
        env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
        self.addCleanup(env.close)
        self.assertEqual(base.scene["feet"].primary_names, [leg+"_foot_collision" for leg in LEGS])
        self.assertEqual(list(base.action_manager.get_term("position").target_ids), list(range(12)))
        mu = privileged(base)[:, 3]
        self.assertTrue((mu >= .3).all() and (mu <= 1.2).all() and mu.std() > .05)
        cmd = base.command_manager.get_term("mob")
        runner = Runner(env, asdict(agent), device="cuda:0")
        obs = env.get_observations()
        self.assertEqual(obs["actor"].shape, (32, HISTORY*FRAME))
        self.assertEqual(obs["critic"].shape, (32, 66))
        with torch.inference_mode():
            for _ in range(4):
                obs, rewards, _, _ = env.step(torch.zeros(32, 12, device=env.device))
                self.assertTrue(torch.isfinite(rewards).all())
            history = obs["actor"].clone()
            phase = cmd.phase.clone()
            reset_obs, _ = base.reset(env_ids=torch.tensor([0], device=env.device))
            torch.testing.assert_close(reset_obs["actor"][1:], history[1:])
            torch.testing.assert_close(cmd.phase[1:], phase[1:])
            h = reset_obs["actor"][0].reshape(HISTORY, FRAME)
            torch.testing.assert_close(h, h[-1:].expand_as(h))
        runner.learn(num_learning_iterations=1)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"model.pt")
            runner.grid[0, 0, 0] = .6
            runner.save(path)
            other = Runner(env, asdict(agent), device="cuda:0")
            other.load(path, map_location="cuda:0")
            torch.testing.assert_close(runner.grid, other.grid)
            self.assertTrue(other.alg.est_optimizer.state)
            self.assertGreater(other.alg.return_stats.count.item(), 0)
            with torch.inference_mode():
                obs = env.get_observations()
                torch.testing.assert_close(runner.alg.actor(obs), other.alg.actor(obs))
