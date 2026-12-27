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


def him_velocity(env):
    """HIM estimator target: heading-frame vx, vy and world vertical speed."""
    return torch.cat((twist(env)[:, :2], env.scene["robot"].data.root_link_lin_vel_w[:, 2:]), dim=1)


def gravity_error(env):
    pitch, _ = cmd(env).posture()
    g = env.scene["robot"].data.projected_gravity_b
    return (2 + 2 * (g[:, 2] * pitch.cos() - g[:, 0] * pitch.sin())).clamp_min(0.)


def pose(env):
    err = gravity_error(env)
    return .60 * torch.exp(-err / .16) + .40 - .45 * err


def height(env):
    _, target = cmd(env).posture()
    return torch.exp(-((env.scene["robot"].data.root_link_pos_w[:, 2] - target) / .095)**2)


def velocity_delta(env):
    return twist(env) - cmd(env).command[:, :3]


def error_vel_xy(env):
    return velocity_delta(env)[:, :2].norm(dim=1)


def error_vel_yaw(env):
    return velocity_delta(env)[:, 2].abs()


def tracking(env, angular):
    err = velocity_delta(env).square()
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
    return data.root_link_ang_vel_w[:, :2].square().sum(1)


def lin_vel_z(env, ramp_s):
    """Penalize world vertical motion only after the requested mode is reached."""
    term = cmd(env)
    # A new command may arrive between compute() and reward evaluation.
    gain = term.at_target_mode() * (term.steady_time / ramp_s).clamp(0., 1.)
    return gain * env.scene["robot"].data.root_link_lin_vel_w[:, 2].square()


def stand_still(env):
    """Joint offset from the reference pose during a zero-velocity quad hold."""
    term = cmd(env)
    offset = (env.scene["robot"].data.joint_pos - term.reference()).square().sum(1)
    return term.standing() * offset


def free_legs(env):
    """Raised pair near the default joint angles while holding a biped stance."""
    term = cmd(env)
    t = term.command[:, 6]
    data = env.scene["robot"].data
    raised = torch.where(t[:, None] > 0, term.front, ~term.front).repeat_interleave(3, dim=1)
    err = ((data.joint_pos - data.default_joint_pos).square() * raised).sum(1)
    hold = term.at_target_mode() & (t.abs() > .99)
    return hold * torch.exp(-err)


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


class DofAcceleration:
    """Go2_Cts finite difference over a control step, excluding the floating base."""

    def __init__(self, cfg, env):
        self.previous = torch.zeros_like(env.scene["robot"].data.joint_vel)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.previous.zero_()
        else:
            self.previous[env_ids] = 0.

    def __call__(self, env):
        velocity = env.scene["robot"].data.joint_vel
        acceleration = (velocity - self.previous) / env.step_dt
        self.previous.copy_(velocity)
        return acceleration.square().sum(dim=1)


def hip_action_limit(env):
    # Leave the central two thirds of the hip residual range unpenalized.
    return (env.action_manager.action[:, ::3].abs() - 2.).relu().square().mean(1)


def hip_clip_fraction(env):
    return (env.action_manager.action[:, ::3].abs() >= 3.).float().mean(1)


def hip_angles(env):
    """Go2 XML orders hip, thigh and calf for each leg."""
    return env.scene["robot"].data.joint_pos[:, 0::3]


def hip_deviation(env):
    # Regularize measured angles around the reference. Penalize excursions beyond 6 degrees more.
    q = hip_angles(env) - cmd(env).reference()[:, 0::3]
    return (q.square() + 3. * (q.abs() - math.radians(6.)).relu().square()).mean(1)


def hip_abs_deg(env):
    return hip_angles(env).abs().mean(1).rad2deg()


def hip_peak_deg(env):
    return hip_angles(env).abs().amax(1).rad2deg()
