import math
import torch
from torch.nn.functional import normalize


def cmd(env):
    return env.command_manager.get_term("cmd")


def twist(env):
    """Ground-plane frame from the lateral axis, valid even when nose is vertical."""
    data = env.scene["robot"].data
    w, x, y, z = data.root_link_quat_w.unbind(1)
    left = normalize(torch.stack((2*(x*y-w*z), 1-2*(x*x+z*z)), dim=1), dim=1)
    vx, vy, _ = data.root_link_lin_vel_w.unbind(1)
    return torch.stack((vx*left[:, 1] - vy*left[:, 0],
                        vx*left[:, 0] + vy*left[:, 1],
                        data.root_link_ang_vel_w[:, 2]), dim=1)


def gravity_error(env):
    pitch = -math.radians(78) * cmd(env).command[:, 6]
    g = env.scene["robot"].data.projected_gravity_b
    return (2 + 2 * (g[:, 2] * pitch.cos() - g[:, 0] * pitch.sin())).clamp_min(0.)


def pose(env):
    err = gravity_error(env)
    return .60 * torch.exp(-err / .16) + .40 - .45 * err


def height(env):
    target = .31 + .205 * cmd(env).command[:, 6].abs()
    return torch.exp(-((env.scene["robot"].data.root_link_pos_w[:, 2] - target) / .095)**2)


def tracking(env, angular):
    err = (twist(env) - cmd(env).command[:, :3]).square()
    cost = err[:, 2] / .45**2 if angular else err[:, :2].sum(1) / .32**2
    return torch.exp(-cost - gravity_error(env) / .5)


def contacts(env):
    return (env.scene["feet"].data.found > 0).float()


def clearance(env):
    return env.scene["robot"].data.site_pos_w[:, cmd(env).site_ids, 2] - .022


def stepping(env):
    active, swing = cmd(env).gait()
    on = contacts(env)
    z = clearance(env)
    # Require a lifted foot, not just a momentary drop in contact force.
    lifted = (1 - on) * torch.exp(-((z - .045 * swing) / .023)**2)
    score = torch.where(swing > 0, lifted, on)
    return (score * active).sum(1) / active.sum(1) * torch.exp(-gravity_error(env) / .6)


def support(env):
    active, _ = cmd(env).gait()
    on = contacts(env)
    z = clearance(env)
    floating = ((z / .24).clamp(0, 1) * (1-on) * ~active).sum(1) / 2
    loaded = (on * active).amax(1)
    return loaded * torch.where(active.all(1), 1., floating)


def slip(env):
    v = env.scene["robot"].data.site_lin_vel_w[:, cmd(env).site_ids, :2]
    return (contacts(env) * v.square().sum(2)).sum(1)


def wobble(env):
    data = env.scene["robot"].data
    return (data.root_link_ang_vel_w[:, :2].square().sum(1)
            + 5 * data.root_link_lin_vel_w[:, 2].square())


def fallen(env):
    data = env.scene["robot"].data
    hit = (env.scene["body_ground"].data.found > 0).any(1)
    g = data.projected_gravity_b
    return hit | (data.root_link_pos_w[:, 2] < .16) | (g[:, 2] > .5) | (g[:, 1].abs() > .88)


def achieved(env, rear):
    on = contacts(env)
    support_pair, free_pair = (on[:, 2:], on[:, :2]) if rear else (on[:, :2], on[:, 2:])
    t = cmd(env).command[:, 6] * (1 if rear else -1)
    return ((t > .99) & (gravity_error(env) < .07) & (support_pair.sum(1) > 0)
            & (free_pair.sum(1) == 0)).float()


def hip_angles(env):
    """Go2 XML orders hip, thigh and calf for each leg."""
    return env.scene["robot"].data.joint_pos[:, 0::3]


def hip_deviation(env):
    # Regularize measured angles. Penalize excursions beyond 6 degrees more.
    q = hip_angles(env)
    return (q.square() + 3. * (q.abs() - math.radians(6.)).relu().square()).mean(1)


def hip_abs_deg(env):
    return hip_angles(env).abs().mean(1).rad2deg()


def hip_peak_deg(env):
    return hip_angles(env).abs().amax(1).rad2deg()
