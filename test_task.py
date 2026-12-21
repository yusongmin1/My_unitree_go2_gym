"""Fast CPU checks of the task contract, without compiling Warp kernels."""
from types import SimpleNamespace
import math
import unittest
import mujoco
import torch
from mjlab.tasks.registry import load_env_cfg
from go2_stand import TASK, LEGS, ACTOR_DIM, EXPERIMENT
from go2_stand.robot import spec
from go2_stand.objectives import twist, gravity_error, hip_deviation, contacts


class TestSwitch(unittest.TestCase):
    def setUp(self):
        self.cfg = load_env_cfg(TASK)
        robot = SimpleNamespace(find_sites=lambda *a, **k: ([1, 2, 3, 4], LEGS))
        self.env = SimpleNamespace(num_envs=8, device="cpu", common_step_counter=0,
                                   scene={"robot": robot})
        self.term = self.cfg.commands["cmd"].build(self.env)
        self.env.command_manager = SimpleNamespace(get_term=lambda key: self.term)
        self.ids = torch.arange(8)
        self.term.reset(self.ids)
        self.term.compute(0., self.ids)

    def test_actor_contract(self):
        from mjlab.tasks.registry import load_rl_cfg
        for play in (False, True):
            groups = load_env_cfg(TASK, play=play).observations
            actor, critic = groups["actor"].terms, groups["critic"].terms
            self.assertEqual(tuple(actor), ("cmd", "gyro", "gravity", "joint_pos",
                                             "joint_vel", "last_action"))
            self.assertEqual(actor["gyro"].params["sensor_name"], "robot/imu_ang_vel")
            self.assertEqual(ACTOR_DIM, 9 + 3 + 3 + 12 + 12 + 12)
            self.assertIs(critic["velocity"].func, twist)
            self.assertIs(critic["contact"].func, contacts)
            self.assertEqual(set(critic) - set(actor), {"velocity", "contact", "clearance"})
        self.assertEqual(load_rl_cfg(TASK).obs_groups["actor"], ("actor",))
        self.assertEqual(load_rl_cfg(TASK).experiment_name, EXPERIMENT)

    def test_native_actor_isolation(self):
        import numpy as np
        from sim2sim import NativeGo2
        from unittest.mock import patch
        # Construct a real native scene without depending on a training run.
        with patch("sim2sim.load_policy", return_value=(None, 3., None)):
            sim = NativeGo2()
        sim.term.set_command(1, .12, .15, -.4)
        d = sim.data
        d.sensordata[sim.gyro:sim.gyro+3] = [.3, -.2, .5]
        before = sim.observe()
        self.assertEqual(before.shape, (ACTOR_DIM,))
        np.testing.assert_allclose(before[:3], [.12, .15, -.4])
        np.testing.assert_allclose(before[9:12], [.3, -.2, .5])
        # Change only simulator truth while holding the IMU sample fixed.
        d.qvel[:6] = [1., -1., .5, 1., -1., 2.]
        d.sensordata[sim.feet] = 1. - d.sensordata[sim.feet]
        np.testing.assert_array_equal(before, sim.observe())
        np.testing.assert_allclose(sim.twist(), [1., -1., 2.])

    def test_neutral_hips(self):
        self.assertTrue((self.term.table[:, ::3] == 0.).all())
        cfg = self.cfg.actions["residual"]
        self.assertLess(cfg.scale[".*hip_joint"] * 3., math.radians(10.))
        q = torch.zeros(4, 12)
        q[0, 1::3] = 1.
        q[1, ::3] = math.radians(3.)
        q[2, ::3] = math.radians(-3.)
        q[3, ::3] = math.radians(12.)
        self.env.scene["robot"].data = SimpleNamespace(joint_pos=q)
        cost = hip_deviation(self.env)
        self.assertEqual(cost[0], 0.)
        self.assertEqual(cost[1], cost[2])
        self.assertGreater(cost[3], 16. * cost[1])
        self.assertLess(self.cfg.rewards["hip_neutral"].weight, 0.)

    def test_model(self):
        model = spec().compile()
        self.assertEqual(model.nq, 19)
        self.assertEqual([model.joint(i).name for i in range(1, 13)],
                         [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")])
        data = mujoco.MjData(model)
        data.qpos[:7] = [.0, .0, .313, 1., .0, .0, .0]
        data.qpos[7:] = [0., .82, -1.64] * 4
        mujoco.mj_forward(model, data)
        for leg in LEGS:
            self.assertAlmostEqual(data.site(leg).xpos[2], .022, delta=.001)

    def test_nominal_transfer(self):
        # Isolate sagittal push-off from the alternating gait and PPO residual.
        from mjlab.scene import Scene
        self.cfg.scene.num_envs = 1
        model = Scene(self.cfg.scene, device="cpu").compile()
        self.cfg.sim.mujoco.apply(model)
        order = model.actuator_trnid[:, 0] - 1
        for mode, direction in ((1, -1.), (2, 1.)):
            data = mujoco.MjData(model)
            data.qpos[:7] = [0., 0., .313, 1., 0., 0., 0.]
            data.qpos[7:] = [0., .82, -1.64] * 4
            self.term.reset(self.ids)
            self.term.cfg.frequency = 0.
            self.term.phase.zero_()
            self.term.set_command(mode)
            for frame in range(49):
                self.term.compute(.0 if frame == 0 else .02)
                data.ctrl[:] = self.term.reference()[0].numpy()[order]
                mujoco.mj_step(model, data, nstep=4)
            angle = direction * 2 * math.atan2(data.qpos[5], data.qpos[3])
            self.assertAlmostEqual(angle, math.radians(78), delta=.17)
            self.assertAlmostEqual(data.qpos[2], .516, delta=.05)

    def test_commands(self):
        t = self.term
        self.assertTrue((t.command[:, 3] == 1).all())
        self.assertTrue((t.command[:, :3] == 0).all())
        for mode, target, frames in ((1, 1, 41), (2, -1, 81), (0, 0, 41)):
            t.set_command(mode, .25, -.1, .2)
            for _ in range(frames):
                prev = t.command[:, 6].clone()
                t.compute(.02)
                self.assertLessEqual(float((t.command[:, 6] - prev).abs().max()), .02501)
                self.assertTrue(t.reference().isfinite().all())
            self.assertTrue((t.command[:, 6] == target).all())
            self.assertTrue((t.command[:, 3 + mode] == 1).all())
            torch.testing.assert_close(t.command[0, :3], torch.tensor([.25, -.1, .2]))
        t.set_command(2)
        t.compute(.02)
        before = t.command[1:].clone()
        t.reset(self.ids[:1])
        t.compute(0., self.ids[:1])
        torch.testing.assert_close(before, t.command[1:])
        self.assertEqual(t.command[0, 3], 1.)

    def test_automatic_and_manual(self):
        t = self.term
        t.compute(1.5)
        self.assertTrue((t.command[:, 3] == 0).all())
        self.assertTrue((t.command[:, :3].abs() <= .2 * t.speed).all())
        old = t.command[:, 3:6].clone()
        t.compute(5.)
        self.assertFalse((old == t.command[:, 3:6]).all(1).any())
        # Mirror the Viser widgets to check manual mode and velocity selection.
        self.env.episode_length_buf = torch.ones(8)
        t.manual = (lambda: 1, ("Auto", "Quad", "Rear", "Front"),
                    SimpleNamespace(value="Front"),
                    [SimpleNamespace(value=x) for x in (.14, .2, -.3)])
        t.compute(.02)
        torch.testing.assert_close(t.command[1, :6],
                                   torch.tensor([.14, .2, -.3, 0., 0., 1.]))

    def test_zero_speed_march(self):
        t = self.term
        for mode, expected in ((0, [1,1,1,1]), (1, [0,0,1,1]), (2, [1,1,0,0])):
            t.set_command(mode)
            for _ in range(81):
                t.compute(.02)
            cycles = []
            for _ in range(30):
                active, swing = t.gait()
                cycles.append(active & (swing > .5))
                t.compute(.02)
            lifts = torch.stack(cycles)
            self.assertTrue((t.command[:, :3] == 0).all())
            self.assertEqual(lifts.any(0)[0].int().tolist(), expected)
            self.assertFalse((lifts[:, :, ::2] & lifts[:, :, 1::2]).any())

    def test_vertical_heading(self):
        for mode, sign in ((1, -1), (2, 1)):
            p = sign * math.radians(78)
            self.term.set_command(mode)
            for _ in range(81):
                self.term.compute(.02)
            self.env.scene["robot"].data = SimpleNamespace(
                root_link_quat_w=torch.tensor([[math.cos(p/2), 0., math.sin(p/2), 0.]]),
                root_link_lin_vel_w=torch.tensor([[.3, -.2, .4]]),
                root_link_ang_vel_w=torch.tensor([[.2, .9, .7]]),
                projected_gravity_b=torch.tensor([[math.sin(p), 0., -math.cos(p)]]))
            torch.testing.assert_close(twist(self.env), torch.tensor([[.3, -.2, .7]]))
            self.assertLess(gravity_error(self.env).max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
