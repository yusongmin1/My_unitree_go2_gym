"""Play a Go2 mjlab checkpoint in native CPU MuJoCo with a gamepad or keyboard."""
import argparse
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "glfw")
import glfw
import mujoco as mj
import numpy as np
import torch
from mjlab.scene import Scene
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from go2_stand import LEGS
from go2_stand.config import make_env, make_runner
from go2_stand.controls import Controls, read_pad, run_window

RUNS = Path(__file__).resolve().parent / "logs/rsl_rl/go2_stand"
MODES = ("QUAD", "REAR", "FRONT")


def load_policy(path):
    cfg = make_runner()
    a = cfg.actor
    actor = MLPModel(TensorDict({"actor": torch.zeros(1, 58)}, batch_size=[1]),
                     cfg.obs_groups, "actor", 12, hidden_dims=a.hidden_dims,
                     activation=a.activation, obs_normalization=a.obs_normalization,
                     distribution_cfg=a.distribution_cfg.copy())
    if path is None:
        candidates = sorted(RUNS.glob("*/model_*.pt"),
                            key=lambda p: (p.parent.name, int(p.stem.split("_")[-1])),
                            reverse=True)
        if not candidates:
            raise FileNotFoundError(f"No Go2 checkpoints under {RUNS}. Use --checkpoint.")
    else:
        candidates = [path]
    for candidate in candidates:
        try:
            # The latest checkpoint may still be in the process of being written.
            saved = torch.load(candidate, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError) as exc:
            if path is not None or candidate == candidates[-1]:
                raise
            print(f"Skipping unreadable checkpoint {candidate}: {exc}")
            continue
        actor.load_state_dict(saved["actor_state_dict"], strict=True)
        print(f"Loaded {candidate}")
        return actor.eval().as_jit().eval(), cfg.clip_actions, candidate


class NativeGo2:
    """Only scene construction and reference generation use the mjlab task config."""

    def __init__(self, checkpoint=None):
        self.policy, self.clip, self.checkpoint = load_policy(checkpoint)
        cfg = make_env(play=True)
        scene = Scene(cfg.scene, device="cpu")
        m = self.model = scene.compile()
        cfg.sim.mujoco.apply(m)
        self.data = mj.MjData(m)
        self.decimation = cfg.decimation
        self.dt = self.decimation * m.opt.timestep
        # SwitchCommand uses the scene's ordered foot sites, phase and pose table.
        context = SimpleNamespace(scene=scene, device="cpu", num_envs=1, common_step_counter=0)
        self.term = cfg.commands["cmd"].build(context)
        self.max_speed = np.array(self.term.cfg.max_speed)
        self.names = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip","thigh","calf")]
        ids = [m.joint("robot/" + n).id for n in self.names]
        self.qidx, self.vidx = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
        # The XML actuators group calves at the end. Policy outputs use joint order.
        self.order = [ids.index(j) for j in m.actuator_trnid[:, 0]]
        if sorted(self.order) != list(range(12)):
            raise ValueError("Unexpected Go2 actuator layout")
        scale = cfg.actions["residual"].scale
        self.scale = np.array([next(v for pat, v in scale.items() if re.fullmatch(pat, n))
                               for n in self.names])
        self.feet = [m.sensor(f"feet_{leg}_foot_collision_found").adr[0] for leg in LEGS]
        self.body_contacts = [m.sensor(i).adr[0] for i in range(m.nsensor)
                              if m.sensor(i).name.startswith("body_ground_")
                              and m.sensor(i).name.endswith("_found")]
        self.root = m.body("robot/base_link").id
        self.default = m.key_qpos[0, self.qidx].copy()
        self.reset()

    def reset(self):
        mj.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.ctrl[:] = self.default[self.order]
        mj.mj_forward(self.model, self.data)
        self.last = np.zeros(12, dtype=np.float32)
        self.term.buf.zero_()
        self.term.phase.zero_()
        self.term.set_command(0)
        self.term.compute(0.)
        self.mode = 0

    def twist(self):
        d = self.data
        R = d.xmat[self.root].reshape(3, 3)
        lx, ly = R[:2, 1] / max(np.linalg.norm(R[:2, 1]), 1e-8)
        vx, vy = d.qvel[:2]
        return np.array([vx*ly - vy*lx, vx*lx + vy*ly, R[2] @ d.qvel[3:6]])

    def observe(self):
        d = self.data
        gravity = -d.xmat[self.root, 6:9]
        return np.concatenate((self.term.command[0].numpy(), self.twist(), d.qvel[3:6],
                               gravity, d.qpos[self.qidx] - self.default,
                               d.qvel[self.vidx] * .05, self.last,
                               d.sensordata[self.feet] > 0)).astype(np.float32)

    @torch.no_grad()
    def step(self, mode, velocity):
        self.mode = mode
        self.term.set_command(mode, *np.clip(velocity, -self.max_speed, self.max_speed))
        obs = torch.from_numpy(self.observe()).unsqueeze(0)
        action = self.policy(obs).clamp(-self.clip, self.clip)[0].numpy()
        target = self.term.reference()[0].numpy() + self.scale * action
        if not np.isfinite(target).all():
            raise FloatingPointError("Non-finite policy output")
        self.last = action
        self.data.ctrl[:] = target[self.order]
        mj.mj_step(self.model, self.data, nstep=self.decimation)
        mj.mj_forward(self.model, self.data)
        self.term.compute(self.dt)

    def fallen(self):
        d = self.data
        gravity = -d.xmat[self.root, 6:9]
        return (d.qpos[2] < .16 or gravity[2] > .5 or abs(gravity[1]) > .88
                or (d.sensordata[self.body_contacts] > 0).any())


def smoke_test(sim):
    """Run both switch directions at rest and in motion without resetting mid-trial."""
    for sequence in [(0, 1, 2, 0), (0, 2, 1, 0)]:
        for speed in [(0., 0., 0.), (.18, .05, .2)]:
            sim.reset()
            print(f"sequence={sequence}  command={speed}")
            for mode, seconds in zip(sequence, (2., 4., 4., 4.)):
                velocities, states = [], []
                for i in range(round(seconds / sim.dt)):
                    sim.step(mode, speed)
                    if sim.fallen():
                        raise RuntimeError(f"Fall at {sim.data.time:.2f} s, target {MODES[mode]}")
                    if (i+1)*sim.dt > seconds-1.5:
                        velocities.append(sim.twist())
                        states.append(sim.data.sensordata[sim.feet] > 0)
                contacts = np.asarray(states)
                active = np.array(((1,1,1,1),(0,0,1,1),(1,1,0,0))[mode], dtype=bool)
                valid = contacts[:, active].any(1) & ~contacts[:, ~active].any(1)
                strikes = (~contacts[:-1] & contacts[1:]).sum(0)
                print(f"  {MODES[mode]:5}  mean velocity {np.mean(velocities, 0).round(3)}"
                      f"  support {valid.mean():.1%}  touchdowns {strikes}")
                if valid.mean() < .9 or (strikes[active] < 1).any():
                    raise RuntimeError("Expected support or stepping was not reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Default: latest training checkpoint")
    parser.add_argument("--pad", type=int, choices=range(16), help="GLFW joystick ID (auto by default)")
    parser.add_argument("--deadzone", type=float, default=.12)
    parser.add_argument("--gain", type=float, default=1., help="Fraction of command range, 0 to 1")
    parser.add_argument("--mapping", type=Path, help="Additional GLFW gamecontrollerdb.txt mappings")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--headless", action="store_true", help="Run automatic native simulation checks")
    group.add_argument("--check-pad", action="store_true", help="Print gamepad state until Ctrl+C")
    group.add_argument("--window-test", action="store_true", help="Test rendering and inputs with hidden window")
    args = parser.parse_args()
    if not 0 <= args.deadzone < 1 or not 0 <= args.gain <= 1:
        parser.error("Require 0 <= deadzone < 1 and 0 <= gain <= 1")
    torch.set_num_threads(1)
    if args.headless:
        smoke_test(NativeGo2(args.checkpoint))
        return
    if not glfw.init():
        raise SystemExit("GLFW needs a desktop display. For a CPU check use --headless.")
    try:
        if args.mapping and not glfw.update_gamepad_mappings(args.mapping.read_text()):
            raise SystemExit("Failed to load gamepad mapping")
        if args.check_pad:
            while True:
                print(read_pad(args.pad), flush=True)
                time.sleep(.2)
        sim = NativeGo2(args.checkpoint)
        run_window(sim, Controls(sim.max_speed * args.gain, args.deadzone), args.pad,
                   MODES, args.window_test)
    except KeyboardInterrupt:
        pass
    finally:
        glfw.terminate()


if __name__ == "__main__":
    main()
