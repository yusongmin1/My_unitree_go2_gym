"""Deploy-style native MuJoCo Sim2Sim for the Go2 stand-switch policy."""
import argparse
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "glfw")
import mujoco
import mujoco.viewer
import numpy as np
import torch

from go2_stand import ACTOR_DIM, LEGS
from go2_stand.checkpoints import resolve_checkpoint
from go2_stand.controls import Controls, InputReader, draw_arrows
from go2_stand.motion import CALF_ARMATURE, HIP_ARMATURE, MODE_SPEED, OMEGA, Motion

MODES = ("QUAD", "REAR", "FRONT")


class Sim2simCfg:
    class sim_config:
        mujoco_model_path = str(Path(__file__).resolve().parents[1] / "go2_stand/xmls/scene_go2.xml")
        dt = .005
        decimation = 4
        deadzone = .12
        gears = (.5, 1.)

    class robot_config:
        kps = np.tile([HIP_ARMATURE * OMEGA**2, HIP_ARMATURE * OMEGA**2,
                       CALF_ARMATURE * OMEGA**2], 4)
        kds = np.tile([4 * HIP_ARMATURE * OMEGA, 4 * HIP_ARMATURE * OMEGA,
                       4 * CALF_ARMATURE * OMEGA], 4)
        tau_limit = np.tile([23.7, 23.7, 35.5], 4)
        default_dof_pos = np.tile([0., .82, -1.64], 4)
        action_scale = np.tile([.055, .38, .35], 4)
        clip_actions = 3.
        max_speed = np.array(MODE_SPEED)
        init_height = .3141


class Command(Motion):
    """Single-env command term matching the training SwitchCommand contract."""

    def __init__(self):
        self.device = "cpu"
        self.buf = torch.zeros(1, 9)
        self.phase = torch.zeros(1)
        self.init_motion()

    def set_command(self, mode, vx=0., vy=0., wz=0.):
        if mode not in (0, 1, 2) or not np.isfinite([vx, vy, wz]).all():
            raise ValueError("Expected mode 0/1/2 and finite velocities")
        self.buf[0, :3] = torch.tensor([vx, vy, wz])
        self.buf[0, 3:6] = 0.
        self.buf[0, 3 + mode] = 1.
        self._update_command()

    def compute(self, dt):
        self.advance(dt)
        self._update_command()


class HistoryPolicy:
    """HIM actor on a frame-major history, oldest first, backfilled on reset like mjlab."""

    def __init__(self, state):
        from go2_stand.him import deterministic_policy
        self.network = deterministic_policy(state)
        self.frames = None

    def reset(self):
        self.frames = None

    def __call__(self, obs):
        if self.frames is None:
            self.frames = obs.repeat(1, self.network.history, 1)
        else:
            self.frames = torch.cat((self.frames[:, 1:], obs[:, None]), 1)
        return self.network(self.frames.flatten(1))


def load_policy(path=None, him=False, noref=False):
    candidate, state = resolve_checkpoint(path, him, noref)
    if him:
        print(f"Loaded HIM {candidate}")
        return HistoryPolicy(state), candidate
    layers = []
    width = ACTOR_DIM
    for i in (0, 2, 4, 6):
        weight = state[f"mlp.{i}.weight"]
        layer = torch.nn.Linear(width, weight.shape[0])
        layer.load_state_dict({"weight": weight, "bias": state[f"mlp.{i}.bias"]})
        layers.append(layer)
        width = layer.out_features
        if i != 6:
            layers.append(torch.nn.ELU())
    if width != 12:
        raise ValueError(f"Expected 12 actions, got {width}")
    network = torch.nn.Sequential(*layers).eval()
    mean, std = state["obs_normalizer._mean"], state["obs_normalizer._std"]

    def policy(obs):
        return network((obs - mean) / (std + .01))

    policy.reset = lambda: None
    print(f"Loaded {candidate}")
    return policy, candidate


def build_model(cfg):
    spec = mujoco.MjSpec.from_file(cfg.sim_config.mujoco_model_path)
    spec.option.timestep = cfg.sim_config.dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.impratio = 5.
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    for geom in spec.geoms:
        if geom.name.endswith("_collision"):
            geom.contype, geom.conaffinity = 1, 0
            geom.condim = 1
            if geom.name.endswith("_foot_collision"):
                geom.condim, geom.priority = 3, 1
                geom.friction[0] = .6
                geom.solimp[:3] = (.9, .95, .023)
    names = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")]
    for i, name in enumerate(names):
        spec.joint(name).armature = CALF_ARMATURE if i % 3 == 2 else HIP_ARMATURE
        limit = cfg.robot_config.tau_limit[i]
        actuator = spec.add_actuator(
            name=name + "_pd", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
            forcelimited=True, forcerange=[-limit, limit])
        actuator.set_to_position(kp=cfg.robot_config.kps[i], kv=cfg.robot_config.kds[i])
    return spec.compile()


def make_index(model, cfg):
    names = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")]
    ids = [model.joint(n).id for n in names]
    return {
        "qidx": np.array([model.jnt_qposadr[i] for i in ids]),
        "vidx": np.array([model.jnt_dofadr[i] for i in ids]),
        "order": [ids.index(j) for j in model.actuator_trnid[:, 0]],
        "default": cfg.robot_config.default_dof_pos.copy(),
        "gyro": model.sensor("imu_ang_vel").adr[0],
        "root": model.body("trunk").id,
        "floor": model.geom("floor").id,
        "foot_geoms": {model.geom(f"{leg}_foot_collision").id for leg in LEGS},
    }


def reset_state(model, data, index, command, height):
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = [0., 0., height, 1., 0., 0., 0.]
    data.qpos[index["qidx"]] = index["default"]
    data.ctrl[:] = index["default"][index["order"]]
    mujoco.mj_forward(model, data)
    command.buf.zero_()
    command.phase.zero_()
    command.set_command(0)
    command.compute(0.)


def twist(data, root):
    R = data.xmat[root].reshape(3, 3)
    lx, ly = R[:2, 1] / max(np.linalg.norm(R[:2, 1]), 1e-8)
    vx, vy = data.qvel[:2]
    return np.array([vx*ly - vy*lx, vx*lx + vy*ly, R[2] @ data.qvel[3:6]])


def get_obs(data, index, command, last_action):
    gravity = -data.xmat[index["root"], 6:9]
    return np.concatenate((command.command[0].numpy(),
                           data.sensordata[index["gyro"]:index["gyro"] + 3],
                           gravity, data.qpos[index["qidx"]] - index["default"],
                           data.qvel[index["vidx"]] * .05, last_action)).astype(np.float32)


def fallen(data, index):
    gravity = -data.xmat[index["root"], 6:9]
    return (data.qpos[2] < .16 or gravity[2] > .5 or abs(gravity[1]) > .88
            or any(index["floor"] in pair and index["foot_geoms"].isdisjoint(pair)
                   for pair in data.contact.geom))


def update_hud(viewer, data, index, command, controls):
    measured = twist(data, index["root"])
    delta = measured - controls.velocity
    t = command.command[0, 6].item()
    status = "CENTER STICKS" if controls.block else (controls.device or "Keyboard")
    hud = (f"Target  {MODES[controls.mode]}    Blend  {t:+.2f}    {status}\n"
           f"Cmd    {controls.velocity[0]:+.2f}  {controls.velocity[1]:+.2f}  "
           f"{controls.velocity[2]:+.2f}    vx / vy / yaw\n"
           f"Actual {measured[0]:+.2f}  {measured[1]:+.2f}  {measured[2]:+.2f}    "
           f"m/s, m/s, rad/s\n"
           f"Error  XY {np.linalg.norm(delta[:2]):.3f} m/s   Yaw {abs(delta[2]):.3f} rad/s")
    viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150,
                       mujoco.mjtGridPos.mjGRID_TOPLEFT, hud, "")])


def run_mujoco(policy, cfg, checkpoint_name):
    model = build_model(cfg)
    data = mujoco.MjData(model)
    index = make_index(model, cfg)
    command = Command()
    reset_state(model, data, index, command, cfg.robot_config.init_height)
    controls = Controls(cfg.robot_config.max_speed, cfg.sim_config.deadzone, cfg.sim_config.gears)
    reader = InputReader()
    dt = cfg.sim_config.decimation * cfg.sim_config.dt
    last_action = np.zeros(12, dtype=np.float32)
    print("A/0: quad | Y/1: rear | X/2: front | B/Space: zero | LB,RB / [ ]: speed gear")
    print("Left stick/WASD: move | Right stick/QE: turn | Start/R: reset | close window: exit")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 2.2
        viewer.cam.azimuth = 115.
        viewer.cam.elevation = -16.
        viewer.cam.lookat[:] = (0., 0., .39)
        mode = -1
        while viewer.is_running():
            step_start = time.time()
            if controls.update(reader.read_pad(), reader.keys, dt):
                reset_state(model, data, index, command, cfg.robot_config.init_height)
                last_action[:] = 0.
                policy.reset()
            if controls.mode != mode:
                mode = controls.mode
                print(f"\n[mode] -> {MODES[mode]}")
            command.set_command(mode, *controls.velocity)
            obs = torch.from_numpy(get_obs(data, index, command, last_action)).unsqueeze(0)
            with torch.no_grad():
                action = policy(obs).clamp(
                    -cfg.robot_config.clip_actions, cfg.robot_config.clip_actions)[0].numpy()
            base = index["default"] if cfg.noref else command.reference()[0].numpy()
            target = base + cfg.robot_config.action_scale * action
            if not np.isfinite(target).all():
                raise FloatingPointError("Non-finite policy output")
            last_action = action
            data.ctrl[:] = target[index["order"]]
            mujoco.mj_step(model, data, nstep=cfg.sim_config.decimation)
            mujoco.mj_forward(model, data)
            command.compute(dt)
            if fallen(data, index):
                print("Fall detected. Resetting to quadruped.")
                controls.reset()
                reset_state(model, data, index, command, cfg.robot_config.init_height)
                last_action[:] = 0.
                policy.reset()
            draw_arrows(viewer, data, controls.velocity)
            update_hud(viewer, data, index, command, controls)
            viewer.sync()
            time_until_next_step = dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load_model", "--checkpoint", dest="checkpoint", type=Path,
                        help="Checkpoint path. Default: latest training checkpoint")
    parser.add_argument("--him", action="store_true", help="Load a HIM checkpoint (go2_stand_him)")
    parser.add_argument("--noref", action="store_true",
                        help="Task without reference motion: targets are offsets from the default pose")
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy, candidate = load_policy(args.checkpoint, args.him, args.noref)
    cfg = Sim2simCfg()
    cfg.noref = args.noref
    if args.noref:
        from go2_stand import NOREF_ACTION_SCALE
        cfg.robot_config.action_scale = np.tile([NOREF_ACTION_SCALE[f".*{j}_joint"]
                                                 for j in ("hip", "thigh", "calf")], 4)
    run_mujoco(policy, cfg, candidate.name)


if __name__ == "__main__":
    main()
