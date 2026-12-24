from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import mujoco
import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from go2_stand import TASK, LEGS
from go2_stand.agile_data import ROOT, CLIPS, TASKS, OBS_DIM, expert_pairs, read
from go2_stand.estimator import SET, History, valid_starts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class TestAgile(unittest.TestCase):
    def test_tasks(self):
        experiments = set()
        for skill, task in TASKS.items():
            cfg = load_env_cfg(task)
            self.assertEqual(cfg.commands["cmd"].skill, skill)
            self.assertAlmostEqual(cfg.decimation * cfg.sim.mujoco.timestep, .02)
            self.assertEqual(load_env_cfg(task, play=True).scene.num_envs, 1)
            experiments.add(load_rl_cfg(task).experiment_name)
        self.assertEqual(len(experiments), 3)
        self.assertNotIn(load_rl_cfg(TASK).experiment_name, experiments)

    def test_motions(self):
        model = mujoco.MjModel.from_xml_path(str(ROOT.parent / "xmls/go2.xml"))
        data = mujoco.MjData(model)
        self.assertEqual(len(list((ROOT / "amp/TO").glob("*.npz"))), 33)
        for skill, names in CLIPS.items():
            gait, stunt = expert_pairs(skill, "cpu")
            self.assertEqual(gait.shape[1], 84)
            self.assertEqual(stunt.shape[1], 84)
            count = 0
            for i, name in enumerate(names):
                clip = read(ROOT / f"go2_{name}.npz")
                count += len(clip["style"]) - 1
                sign = (1 if i else -1)
                axis = 1 if skill == "RB" else 0
                angle = clip["style"][:, axis].sum().item() / 50
                self.assertAlmostEqual(angle, 0. if skill == "RJ" else sign*2*np.pi, delta=.1)
                for row in clip["style"][::8]:
                    data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
                    data.qpos[7:] = row[6:18].numpy()
                    mujoco.mj_forward(model, data)
                    feet = np.stack([data.body(leg+"_foot").xpos for leg in LEGS])
                    np.testing.assert_allclose(feet, row[30:].reshape(4, 3), atol=1e-5)
            self.assertEqual(count, len(stunt))

    def test_trigger_and_resets(self):
        n = 3
        robot = SimpleNamespace(
            joint_names=[f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf")],
            body_names=range(17), data=SimpleNamespace(default_joint_pos=torch.zeros(n, 12),
                                                       heading_w=torch.zeros(n)))
        feet = SimpleNamespace(data=SimpleNamespace(found=torch.zeros(n, 4)))
        env = SimpleNamespace(num_envs=n, device="cpu", step_dt=.02, common_step_counter=0,
                              scene={"robot": robot, "feet": feet},
                              episode_length_buf=torch.arange(n))
        term = load_env_cfg(TASKS["RS"]).commands["cmd"].build(env)
        term.reset(torch.arange(n))
        term.set_command(jump=True, mirror=True, ids=[0, 1])
        term.age[0] = 10
        term.set_command(jump=True, ids=[0])
        self.assertEqual(term.age.tolist(), [10, 0, term.nframes])
        self.assertEqual(term.variant.tolist(), [1, 1, 0])
        term.update_signal(torch.tensor([.50, .30, .30]))
        self.assertEqual(term.command[:, 4].tolist(), [0., 1., 0.])
        self.assertEqual(term.falling.tolist(), [True, False, False])
        feet.data.found[0, 0] = 1
        term.update_signal(torch.tensor([.30, .30, .30]))
        self.assertFalse(term.falling.any())
        term.reset(torch.tensor([1]))
        self.assertFalse(term.active[1])
        self.assertTrue(term.active[0])
        self.assertEqual(term.reference().shape, (n, 12))
        term.age[0] = term.nframes-1
        term.use_estimate = True
        term._update_command()
        self.assertFalse(term.active.any())

    def test_causal_estimator(self):
        model = SET(history=5, width=32, blocks=2)
        x = torch.randn(2, 5, OBS_DIM+4)
        changed = x.clone()
        changed[:, 2, -4:] += 500
        changed[:, 3:] -= 200
        for train in (True, False):
            model.train(train)
            with torch.no_grad():
                torch.testing.assert_close(model(x)[:, :3], model(changed)[:, :3])
        hist = History(model, 2)
        for _ in range(7):
            hist.step(x[:, 0, :OBS_DIM], torch.tensor([False, False]))
        y = hist.step(x[:, 1, :OBS_DIM], torch.tensor([False, True]))
        self.assertEqual(hist.length.tolist(), [5, 1])
        torch.testing.assert_close(y[1], model(x[1:, 1:2])[0, 0], atol=1e-5, rtol=1e-5)

    def test_closed_loop_ignores_ground_truth(self):
        from agile import ClosedLoop
        from tensordict import TensorDict
        t = SimpleNamespace(command=torch.zeros(2, 5), update_signal=lambda h: None)
        env = SimpleNamespace(num_envs=2, episode_length_buf=torch.zeros(2))
        env.unwrapped = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda k: t))
        policy = ClosedLoop(env, lambda obs: obs["actor"], SET(5, 32, 2).eval())
        x = torch.randn(1, OBS_DIM+4).repeat(2, 1)
        x[1, -4:] += 100
        before = x.clone()
        out = policy(TensorDict({"actor": x}, batch_size=[2]))
        torch.testing.assert_close(out[0], out[1])
        torch.testing.assert_close(x, before)

    def test_segments(self):
        reset = torch.tensor([[True, False, False, True, False, False, False]])
        self.assertEqual(valid_starts(reset, 3).tolist(), [[0, 0], [0, 3], [0, 4]])


if __name__ == "__main__":
    unittest.main()
