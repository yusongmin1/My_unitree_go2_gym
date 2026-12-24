"""CPU checks of the HIM actor, estimator update and export, without Warp."""
import unittest

import torch
from tensordict import TensorDict
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage

from go2_stand import ACTOR_DIM, HIM_EXPERIMENT, HIM_HISTORY, HIM_TASK
from go2_stand.him import VELOCITY_GROUP, HIMActor, HIMPPO, export_onnx

DIST = {"class_name": "GaussianDistribution", "init_std": .45, "std_type": "log", "std_range": (.08, .55)}


def observations(n=16):
    return TensorDict({"actor": torch.randn(n, HIM_HISTORY, ACTOR_DIM), "critic": torch.randn(n, 62),
                       VELOCITY_GROUP: torch.randn(n, 3)}, batch_size=[n])


class TestHIM(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.obs = observations()
        groups = {"actor": ["actor"], "critic": ["critic"]}
        self.actor = HIMActor(self.obs, groups, "actor", 12, hidden_dims=(256, 256, 128),
                              obs_normalization=True, distribution_cfg=dict(DIST))
        self.critic = MLPModel(self.obs, groups, "critic", 1, hidden_dims=(256, 256, 128),
                               obs_normalization=True)

    def test_task_config(self):
        cfg = load_env_cfg(HIM_TASK)
        actor = cfg.observations["actor"]
        self.assertEqual((actor.history_length, actor.flatten_history_dim), (HIM_HISTORY, False))
        self.assertIn(VELOCITY_GROUP, cfg.observations)
        self.assertIsNone(cfg.observations["critic"].history_length)
        rl = load_rl_cfg(HIM_TASK)
        self.assertEqual(rl.actor.class_name, "go2_stand.him:HIMActor")
        self.assertEqual(rl.algorithm.class_name, "go2_stand.him:HIMPPO")
        self.assertEqual(rl.experiment_name, HIM_EXPERIMENT)

    def test_actor_input(self):
        self.assertEqual(self.actor.mlp[0].in_features, ACTOR_DIM + 3 + 16)
        self.assertEqual(self.actor.estimator.encoder[0].in_features, HIM_HISTORY * ACTOR_DIM)
        self.assertEqual(self.actor(self.obs, stochastic_output=True).shape, (16, 12))
        # PPO gradients stop at the estimator outputs.
        self.actor(self.obs).sum().backward()
        self.assertTrue(all(p.grad is None for p in self.actor.estimator.parameters()))
        self.assertIsNotNone(self.actor.mlp[0].weight.grad)

    def test_estimator_update(self):
        storage = RolloutStorage("rl", 16, 4, self.obs, [12])
        alg = HIMPPO(self.actor, self.critic, storage, num_mini_batches=2, num_learning_epochs=1)
        before = [p.clone() for p in self.actor.estimator.parameters()]
        with torch.inference_mode():
            for step in range(4):
                obs = observations()
                alg.act(obs)
                dones = torch.zeros(16)
                dones[step] = 1
                alg.process_env_step(observations(), torch.zeros(16), dones, {})
            alg.compute_returns(observations())
        self.assertEqual(int((~alg.valid).sum()), 4)
        from unittest.mock import patch
        from rsl_rl.algorithms import PPO
        seen = []
        ppo_update = PPO.update

        def spy(self_):
            # The estimator must match the rollout while PPO compares log-probs.
            seen.append(all((a == b).all() for a, b in zip(before, self_.actor.estimator.parameters())))
            return ppo_update(self_)

        with patch.object(PPO, "update", spy):
            losses = alg.update()
        self.assertEqual(seen, [True])
        self.assertTrue({"him_estimation", "him_swap"} <= set(losses))
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses.values()))
        self.assertTrue(any((a != b).any() for a, b in zip(before, self.actor.estimator.parameters())))

    def test_onnx_export(self):
        import onnxruntime as ort
        import tempfile
        self.actor.update_normalization(self.obs)
        self.actor.eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/policy.onnx"
            export_onnx(self.actor.state_dict(), path)
            flat = self.obs["actor"].reshape(16, -1).numpy()
            out = ort.InferenceSession(path).run(None, {"obs": flat})[0]
        torch.testing.assert_close(torch.from_numpy(out), self.actor(self.obs).detach(),
                                   atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
