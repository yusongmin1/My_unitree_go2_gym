"""Go2 motion conventions: FL, FR, RL, RR, scalar-first quaternions, 50 Hz."""
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).with_name("motions")
CLIPS = {"RJ": ("longjump_0p7",), "RB": ("backflip_twostep",),
         "RS": ("sideflip_0428", "sideflip_0428_mirror")}
TASKS = {k: f"Mjlab-SET-{k}-Unitree-Go2" for k in CLIPS}
KP = (65., 65., 85.)
KD = (1.8, 1.8, 2.2)
STYLE_DIM = 42
OBS_DIM = STYLE_DIM + 5


def local(q, x):
    t = 2 * torch.linalg.cross(-q[..., 1:], x)
    return x + q[..., :1] * t + torch.linalg.cross(-q[..., 1:], t)


def read(path):
    with np.load(path, allow_pickle=False) as f:
        if f["fps"].item() != 50:
            raise ValueError(f"{path}: expected 50 Hz")
        n = len(f["joint_pos"])
        data = {}
        for name, shape in (("joint_pos", (12,)), ("joint_vel", (12,)),
                            ("body_pos_w", (17, 3)), ("body_quat_w", (17, 4)),
                            ("body_ang_vel_w", (17, 3)), ("body_lin_vel_w", (17, 3))):
            a = f[name]
            if n < 2 or a.shape != (n, *shape) or not np.isfinite(a).all():
                raise ValueError(f"{path}: invalid {name}")
            data[name] = torch.from_numpy(a).float()
    quat = data["body_quat_w"][:, 0]
    if (quat.norm(dim=-1) - 1).abs().max() > .001:
        raise ValueError(f"{path}: invalid root quaternion")
    pos = data["body_pos_w"]
    feet = local(quat[:, None], pos[:, 4::4] - pos[:, :1])
    gravity = local(quat, quat.new_tensor([[0., 0., -1.]]))
    gyro = local(quat, data["body_ang_vel_w"][:, 0])
    data["style"] = torch.cat((gyro, gravity, data["joint_pos"], data["joint_vel"],
                               feet.flatten(1)), 1)
    return data


def expert_pairs(skill, device):
    def transitions(paths):
        pairs = []
        for path in paths:
            x = read(path)["style"]
            pairs.append(torch.cat((x[:-1], x[1:]), 1))
        if not pairs:
            raise FileNotFoundError(f"No Go2 locomotion clips in {ROOT}")
        return torch.cat(pairs).to(device)
    return (transitions(sorted((ROOT / "amp/TO").glob("*.npz"))),
            transitions(ROOT / f"go2_{name}.npz" for name in CLIPS[skill]))


def targets(clip):
    """Estimate PD targets from inverse dynamics and a least-squares support wrench."""
    import mujoco as mj
    from .motion import HIP_ARMATURE, CALF_ARMATURE
    model = mj.MjModel.from_xml_path(str(ROOT.parent / "xmls/go2.xml"))
    model.dof_armature[6:] = np.tile([HIP_ARMATURE, HIP_ARMATURE, CALF_ARMATURE], 4)
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONSTRAINT
    d = mj.MjData(model)
    pos = clip["body_pos_w"][:, 0]
    quat = clip["body_quat_w"][:, 0]
    style = clip["style"]
    v = torch.cat((clip["body_lin_vel_w"][:, 0], style[:, :3], clip["joint_vel"]), 1)
    acc = np.gradient(v.numpy(), .02, axis=0)
    torque = []
    for i in range(len(v)):
        d.qpos[:] = torch.cat((pos[i], quat[i], clip["joint_pos"][i])).numpy()
        d.qvel[:] = v[i].numpy()
        d.qacc[:] = acc[i]
        mj.mj_inverse(model, d)
        tau = d.qfrc_inverse.copy()
        supports = []
        for leg, z in enumerate(clip["body_pos_w"][i, 4::4, 2]):
            if z < .031:
                jac = np.empty((3, model.nv))
                mj.mj_jacSite(model, d, jac, None, leg + 1)
                supports.append(jac)
        if supports:
            jt = np.vstack(supports).T
            forces = np.linalg.lstsq(jt[:6], tau[:6], rcond=.01)[0]
            tau -= jt @ forces
        torque.append(tau[6:])
    effort = torch.from_numpy(np.stack(torque)).float().clamp(-36., 36.)
    kp, kd = (torch.tensor(x * 4) for x in (KP, KD))
    return clip["joint_pos"] + (.01 + kd/kp) * clip["joint_vel"] + effort/kp
