"""Fast CPU checks of the task contract, without compiling Warp kernels."""
from pathlib import Path
import sys
from types import SimpleNamespace
import math
import unittest
import mujoco
import torch
from mjlab.tasks.registry import load_env_cfg
from go2_stand import TASK, LEGS, ACTOR_DIM, EXPERIMENT
from go2_stand.robot import spec
from go2_stand.objectives import twist, gravity_error, hip_deviation, contacts
from go2_stand.motion import FREQUENCY, TRANSITION_S

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def transition_steps(start, target, dt=.02):
    """Control steps for the float32 support blend to reach the target mode (1e-5)."""
    t, step, n = torch.full((1,), float(start)), dt / TRANSITION_S, 0
    while abs(t.item() - target) >= 1e-5:
        t += (target - t).clamp(-step, step)
        n += 1
    return n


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

    def test_vertical_speed_only_during_holds(self):
        self.env.scene["robot"].data = SimpleNamespace(
            root_link_lin_vel_w=torch.tensor([[1., 2., -.5]]).repeat(8, 1),
            root_link_ang_vel_w=torch.zeros(8, 3))
        cfg = self.cfg.rewards["lin_vel_z"]

        def penalty():
            return cfg.weight * cfg.func(self.env, **cfg.params)

        self.assertTrue((self.cfg.rewards["wobble"].func(self.env) == 0.).all())
        self.term.set_command(0)
        for _ in range(10):
            self.term.compute(.02)
        blend = 0
        for mode in (1, 2, 0, 2, 1, 0):
            target = (0, 1, -1)[mode]
            steps, blend = transition_steps(blend, target), target
            torch.testing.assert_close(penalty(), torch.full((8,), -.5))
            self.term.set_command(mode)
            for _ in range(steps):
                self.assertTrue((penalty() == 0.).all())
                self.term.compute(.02)
            for i in range(10):
                torch.testing.assert_close(penalty(), torch.full((8,), -.05 * i))
                self.term.compute(.02)
        self.term.set_command(0, vx=.3)
        self.term.reset(self.ids[:2])
        torch.testing.assert_close(penalty(), torch.tensor([0., 0.] + [-.5] * 6))

    def test_dof_acc(self):
        cfg = self.cfg.rewards["dof_acc"]
        self.assertEqual(cfg.weight, -2.5e-7)
        self.env.step_dt = .02
        velocity = torch.ones(8, 12)
        self.env.scene["robot"].data = SimpleNamespace(joint_vel=velocity)
        term = cfg.func(cfg=cfg, env=self.env)
        torch.testing.assert_close(term(self.env), torch.full((8,), 30000.))
        velocity[:, 0] += 2.
        torch.testing.assert_close(term(self.env), torch.full((8,), 10000.))
        term.reset(torch.tensor([2, 4]))
        expected = torch.zeros(8)
        expected[[2, 4]] = 50000.
        torch.testing.assert_close(term(self.env), expected)
        torch.testing.assert_close(term(self.env), torch.zeros(8))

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

    def test_training_randomization(self):
        for play in (False, True):
            cfg = load_env_cfg(TASK, play=play)
            actor = cfg.observations["actor"]
            self.assertEqual(actor.enable_corruption, not play)
            self.assertIsNone(actor.terms["cmd"].noise)
            self.assertIsNone(actor.terms["last_action"].noise)
            for key, bound in zip(("gyro", "gravity", "joint_pos", "joint_vel"),
                                  (.2, .05, .01, .5), strict=True):
                noise = actor.terms[key].noise
                self.assertEqual((noise.n_min, noise.n_max), (-bound, bound))
            self.assertTrue(all(t.noise is None for t in cfg.observations["critic"].terms.values()))
            for event in ("foot_friction", "encoder_bias", "trunk_com", "joint_reset", "push",
                          "motors", "trunk_mass", "link_mass"):
                self.assertEqual(event in cfg.events, not play)
            if not play:
                self.assertEqual(cfg.events["push"].interval_range_s, (4., 6.))
                self.assertEqual(cfg.episode_length_s, 20.)
                for key in ("kp_range", "kd_range", "torque_multiplier"):
                    self.assertEqual(cfg.events["motors"].params[key], (.9, 1.1))
                self.assertEqual(cfg.events["trunk_mass"].params["ranges"], (-1., 1.))
                self.assertEqual(cfg.events["link_mass"].params["ranges"], (.9, 1.1))
            for act in cfg.scene.entities["robot"].articulation.actuators:
                self.assertEqual((act.delay_min_lag, act.delay_max_lag), (0, 0 if play else 3))

    def test_motor_strength_after_clipping(self):
        from unittest.mock import patch
        from go2_stand.config import randomize_motors
        limits = torch.tensor([[-10., 10.]])
        model = SimpleNamespace(
            actuator_gainprm=torch.full((2, 1, 1), 20.),
            actuator_biasprm=torch.tensor([[[0., -20., -2.]]]).repeat(2, 1, 1),
            actuator_forcerange=limits.repeat(2, 1, 1))
        act = SimpleNamespace(global_ctrl_ids=torch.tensor([0]))
        env = SimpleNamespace(device="cpu", scene={"robot": SimpleNamespace(actuators=[act])},
                              sim=SimpleNamespace(model=model, get_default_field=lambda _: limits))
        with patch("go2_stand.config.dr.pd_gains"):
            randomize_motors(env, torch.tensor([1]), (1., 1.), (1., 1.), (.9, .9))
        for target in (.4, 2., -2.):
            raw = (model.actuator_gainprm[:, 0, 0] * target
                   + model.actuator_biasprm[:, 0, 1] * .1 + model.actuator_biasprm[:, 0, 2])
            out = raw.clamp(*model.actuator_forcerange[:, 0].unbind(1))
            nominal = min(10., max(-10., 20 * (target - .1) - 2))
            torch.testing.assert_close(out, torch.tensor([nominal, .9 * nominal]))

    def test_native_command_matches_training(self):
        from sim2sim import Command
        manual = Command()
        self.term.buf.zero_()
        self.term.phase.zero_()
        for mode in (0, 1, 2, 0):
            for term in (manual, self.term):
                term.set_command(mode, .12, .15, -.4)
            for _ in range(81):
                manual.compute(.02)
                self.term.compute(.02)
                torch.testing.assert_close(manual.command[0], self.term.command[0])
                torch.testing.assert_close(manual.reference()[0], self.term.reference()[0])

    def test_native_actor_isolation(self):
        import numpy as np
        from sim2sim import Command, Sim2simCfg, build_model, get_obs, make_index, twist
        cfg = Sim2simCfg()
        model = build_model(cfg)
        data = mujoco.MjData(model)
        index = make_index(model, cfg)
        command = Command()
        command.set_command(1, .12, .15, -.4)
        data.qpos[:7] = [0., 0., cfg.robot_config.init_height, 1., 0., 0., 0.]
        data.qpos[index["qidx"]] = index["default"]
        mujoco.mj_forward(model, data)
        gyro = index["gyro"]
        data.sensordata[gyro:gyro+3] = [.3, -.2, .5]
        zeros = np.zeros(12, dtype=np.float32)
        before = get_obs(data, index, command, zeros)
        self.assertEqual(before.shape, (ACTOR_DIM,))
        np.testing.assert_allclose(before[:3], [.12, .15, -.4])
        np.testing.assert_allclose(before[9:12], [.3, -.2, .5])
        # Change only simulator truth while holding the IMU sample fixed.
        data.qvel[:6] = [1., -1., .5, 1., -1., 2.]
        np.testing.assert_array_equal(before, get_obs(data, index, command, zeros))
        np.testing.assert_allclose(twist(data, index["root"]), [1., -1., 2.])

    def test_neutral_hips(self):
        # Hips follow TO only while walking; standing and stance-change references keep them at 0.
        self.assertTrue((self.term.quad[::3] == 0.).all())
        self.assertTrue((self.term.stance_q[..., ::3] == 0.).all())
        cfg = self.cfg.actions["residual"]
        self.assertLess(cfg.scale[".*hip_joint"] * 3., math.radians(10.))
        q = torch.zeros(8, 12)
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
        data.qpos[:7] = [.0, .0, .3141, 1., .0, .0, .0]
        data.qpos[7:] = [0., .82, -1.64] * 4
        mujoco.mj_forward(model, data)
        for leg in LEGS:
            self.assertAlmostEqual(data.site(leg).xpos[2], .022, delta=.001)

    def test_armature(self):
        from mjlab.scene import Scene
        self.cfg.scene.num_envs = 1
        model = Scene(self.cfg.scene, device="cpu").compile()
        self.cfg.sim.mujoco.apply(model)
        for actual, expected in zip(model.dof_armature[6:], [.004481386, .004481386, .016520181] * 4, strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_reference_data(self):
        t = self.term
        torch.testing.assert_close(t.reference(), t.quad.expand(8, 12))
        torch.testing.assert_close(t.posture()[1], t.quad_height.expand(8))
        for mode, side in ((1, 0), (2, 1)):
            t.reset(self.ids)
            t.compute(0., self.ids)
            t.set_command(mode)
            previous = t.reference()
            for _ in range(transition_steps(0, 1)):
                t.compute(.02)
                current = t.reference()
                # Biped marching lifts start only beyond half the blend and stay small.
                self.assertLess(float((current - previous).abs().max()), .2)
                previous = current
            # The hold matches the AnyFlip stance end, apart from the marching lift.
            end = t.stance_q[side, 0, -1].expand(8, 12)
            torch.testing.assert_close(current[:, ::3], end[:, ::3])
            self.assertLess(float((current - end).abs().max()), .26)
            pitch, height = t.posture()
            torch.testing.assert_close(pitch, t.stance_pitch[side, 0, -1].expand(8))
            torch.testing.assert_close(height, t.stance_height[side, 0, -1].expand(8))
            self.assertAlmostEqual(float(pitch[0].abs()), math.pi / 2, delta=.01)

    def test_free_legs(self):
        from go2_stand.objectives import free_legs
        t = self.term
        default = torch.tensor([0., .82, -1.64]).repeat(8, 4)
        q = default.clone()
        q[:, 2] += .5   # FL calf
        q[:, 8] += .5   # RL calf
        self.env.scene["robot"].data = SimpleNamespace(joint_pos=q, default_joint_pos=default)
        self.assertTrue((free_legs(self.env) == 0.).all())
        self.assertGreater(self.cfg.rewards["free_legs"].weight, 0.)
        self.assertLess(self.cfg.rewards["free_legs"].weight, self.cfg.rewards["height"].weight)
        for mode in (1, 2):
            t.set_command(mode)
            t.compute(.02)
            # Mid-transition the raised legs follow the stance clip instead.
            self.assertTrue((free_legs(self.env) == 0.).all())
            for _ in range(transition_steps(1, -1)):
                t.compute(.02)
            # Only the raised pair counts: one calf off by 0.5 rad.
            torch.testing.assert_close(free_legs(self.env), torch.full((8,), math.exp(-.25)))

    def test_trot_reference(self):
        t = self.term
        t.set_command(0, .6)
        q = []
        for _ in range(round(1 / (FREQUENCY * .02))):
            t.compute(.02)
            q.append(t.reference()[0])
        q = torch.stack(q)
        # One TO cycle: each diagonal pair bends its knee once, half a cycle apart.
        fl, fr = q[:, 2], q[:, 5]
        self.assertGreater(float(q[:, 1::3].max() - q[:, 1::3].min()), .2)
        self.assertGreater(abs(int(fl.argmin()) - int(fr.argmin())), 6)
        torch.testing.assert_close(q[:, 2], q[:, 11], atol=.05, rtol=0.)

    def test_commands(self):
        t = self.term
        self.assertTrue((t.command[:, 3] == 1).all())
        self.assertTrue((t.command[:, :3] == 0).all())
        blend = 0
        for mode, target in ((1, 1), (2, -1), (0, 0)):
            frames, blend = transition_steps(blend, target), target
            t.set_command(mode, .25, -.1, .2)
            for _ in range(frames):
                prev = t.command[:, 6].clone()
                t.compute(.02)
                self.assertLessEqual(float((t.command[:, 6] - prev).abs().max()), .02 / TRANSITION_S + 1e-5)
                self.assertTrue(t.reference().isfinite().all())
            self.assertTrue(((t.command[:, 6] - target).abs() < 1e-5).all())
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
        self.assertTrue((t.command_counter == 2).all())
        mode = t.command[:, 3:6].argmax(1)
        self.assertTrue((t.command[:, :3].abs() <= t.speed_limits()[mode]).all())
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
                                   torch.tensor([.14, 0., -.3, 0., 0., 1.]))

    def test_stand_draw_does_not_override_support(self):
        from unittest.mock import patch
        t = self.term
        draws = torch.full((8, 9), .75)
        draws[:, 7] = .01
        with patch("torch.rand", return_value=draws):
            # Even a low stand draw must allow quad -> rear -> front.
            for mode in (1, 2):
                t.compute(5.)
                self.assertTrue((t.command[:, 3 + mode] == 1).all())
                self.assertTrue((t.command[:, 0] > 0).all())
            # Front -> quad. Only the first sample is below the 5% threshold.
            draws[1:, 7] = .05
            draws[1:4, 8] = torch.tensor([.1, .55, .85])
            t.compute(5.)
            self.assertTrue((t.command[:, 3] == 1).all())
            self.assertFalse(t.command[0, :3].any())
            self.assertTrue((t.command[1:, 0] > 0).all())
            self.assertEqual((t.command[1:4, 1:3] != 0).tolist(),
                             [[False, False], [False, True], [True, True]])

    def test_speed_curriculum(self):
        t = self.term
        for step, quad in [(0, (.55, .30, .50)), (24000, (.55, .30, .65)),
                           (48000, (.55, .3, .8)),
                           (84000, (.775, .55, .9)), (120000, (1., .8, 1.))]:
            self.env.common_step_counter = step
            torch.testing.assert_close(t.speed_limits()[0], torch.tensor(quad))
            if step == 0:
                torch.testing.assert_close(t.speed_limits()[1:], .2 * t.speed[1:])
            if step >= 48000:
                torch.testing.assert_close(t.speed_limits()[1:], t.speed[1:])
        t.cfg.ramp_steps = 0
        self.env.common_step_counter = 0
        torch.testing.assert_close(t.speed_limits(), t.speed)

    def test_mode_speed_sampling(self):
        from go2_stand.motion import BIPED_SPEED, QUAD_SPEED
        t = self.term
        t.cfg.ramp_steps = 0
        torch.manual_seed(42)
        torch.testing.assert_close(t.speed, torch.tensor([QUAD_SPEED, BIPED_SPEED, BIPED_SPEED]))
        self.assertEqual(QUAD_SPEED, (1., .8, 1.))
        self.assertEqual(BIPED_SPEED[1], 0.)
        seen = torch.zeros(3, 3)
        counts = torch.zeros(3)
        for _ in range(200):
            t.command_counter[:] = 1
            t._resample_command(self.ids)
            mode = t.command[:, 3:6].argmax(1)
            zero = (t.command[:, :3] == 0).all(1)
            counts += torch.stack([((mode == 0) & zero).sum(), (mode > 0).sum(),
                                   ((mode > 0) & zero).sum()])
            self.assertTrue((t.command[:, :3].abs() <= t.speed[mode]).all())
            self.assertTrue((t.command[mode > 0, 1] == 0).all())
            for m in range(3):
                if (mode == m).any():
                    seen[m] = torch.maximum(seen[m], t.command[mode == m, :3].abs().amax(0))
        self.assertGreater(seen[0, 0], .9)
        self.assertGreater(seen[0, 1], .7)
        self.assertGreater(seen[1, 0], .45)
        self.assertEqual(t.cfg.stand_fraction, .05)
        self.assertAlmostEqual((counts[0] / (1600 - counts[1])).item(), .05, delta=.03)
        self.assertAlmostEqual((counts[2] / counts[1]).item(), .35, delta=.05)

    def test_quad_stand_still(self):
        t = self.term
        t.set_command(0)
        t.compute(.02)
        self.assertTrue(t.standing().all())
        self.assertFalse(t.command[:, 7:].any())
        phase = t.phase.clone()
        for _ in range(30):
            t.compute(.02)
            self.assertFalse(t.gait()[1].any())
        torch.testing.assert_close(t.phase, phase)
        torch.testing.assert_close(t.reference(), t.quad.expand(8, 12))

        from go2_stand.objectives import stand_still
        q = t.reference().clone()
        q[:, 2] += .1
        self.env.scene["robot"].data = SimpleNamespace(joint_pos=q)
        t.set_command(0, vx=.2, env_ids=self.ids[:4])
        torch.testing.assert_close(stand_still(self.env), torch.tensor([0.] * 4 + [.01] * 4))
        self.assertLess(self.cfg.rewards["stand_still"].weight, 0.)

        # Any nonzero velocity resumes the gait from the frozen phase.
        t.set_command(0, wz=.1)
        torch.testing.assert_close(t.command[:, 7:].norm(dim=1), torch.ones(8))
        self.assertFalse(t.standing().any())
        t.compute(.02)
        torch.testing.assert_close(t.phase, (phase + FREQUENCY * .02) % 1.)
        # A biped hold at zero speed keeps marching.
        t.set_command(1)
        t.compute(.02)
        self.assertFalse(t.standing().any())

    def test_zero_speed_march(self):
        t = self.term
        for mode, expected in ((1, [0,0,1,1]), (2, [1,1,0,0])):
            t.set_command(mode)
            for _ in range(transition_steps(1, -1)):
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

    def test_hip_output_and_exploration_limits(self):
        from go2_stand.objectives import hip_action_limit, hip_clip_fraction
        from go2_stand.runner import project_std
        from mjlab.tasks.registry import load_rl_cfg
        from rsl_rl.modules.distribution import GaussianDistribution

        cfg = load_rl_cfg(TASK).actor.distribution_cfg.copy()
        cfg.pop("class_name")
        dist = GaussianDistribution(12, **cfg)
        with torch.no_grad():
            dist.log_std_param[::3] = math.log(144.)
            dist.log_std_param[1] = math.log(.01)
        project_std(dist)
        std = dist.log_std_param.exp()
        torch.testing.assert_close(std[::3], torch.full((4,), .55))
        self.assertAlmostEqual(std[1].item(), .08)
        self.assertAlmostEqual(std[2].item(), .45)
        actions = torch.full((2, 12), 3.)
        actions[:, ::3] = torch.tensor([[0., 1., -2., 2.], [3., -3., 2.5, 0.]])
        self.env.action_manager = SimpleNamespace(action=actions)
        torch.testing.assert_close(hip_clip_fraction(self.env), torch.tensor([0., .5]))
        torch.testing.assert_close(hip_action_limit(self.env), torch.tensor([0., .5625]))

    def test_terminal_groups(self):
        from go2_stand.runner import group_episode_lines
        lines = ["Episode_Reward/a: 1", "Episode_Reward/z: 2",
                 "Episode_Termination/time: 3", "Episode_Metrics/error_vel_xy: 4"]
        text = group_episode_lines("start\n" + "\n".join(reversed(lines)) + "\nend\n")
        self.assertEqual([line for line in text.splitlines() if "/" in line], lines)
        self.assertTrue(text.startswith("start\n") and text.endswith("end\n"))

    def test_vertical_heading(self):
        for mode in (1, 2):
            self.term.set_command(mode)
            for _ in range(transition_steps(1, -1)):
                self.term.compute(.02)
            p = float(self.term.posture()[0][0])
            self.assertAlmostEqual(abs(p), math.radians(90), delta=.01)
            self.env.scene["robot"].data = SimpleNamespace(
                root_link_quat_w=torch.tensor([[math.cos(p/2), 0., math.sin(p/2), 0.]]),
                root_link_lin_vel_w=torch.tensor([[.3, -.2, .4]]),
                root_link_ang_vel_w=torch.tensor([[.2, .9, .7]]),
                projected_gravity_b=torch.tensor([[math.sin(p), 0., -math.cos(p)]]))
            torch.testing.assert_close(twist(self.env), torch.tensor([[.3, -.2, .7]]))
            self.assertLess(gravity_error(self.env).max(), 1e-5)
            self.term.set_command(mode, 0., .2, .8)
            for key, expected in (("error_vel_xy", .5), ("error_vel_yaw", .1)):
                metric = self.cfg.metrics[key]
                self.assertEqual(metric.reduce, "mean")
                torch.testing.assert_close(metric.func(self.env), torch.full((8,), expected))


if __name__ == "__main__":
    unittest.main()
