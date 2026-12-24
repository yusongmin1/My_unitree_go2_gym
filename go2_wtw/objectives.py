"""Table 1 with Go2 kinematics and the released implementation's reward shaping."""
import math
import torch
from mjlab.envs import mdp
from .command import contact_probability


def command(env):
    return env.command_manager.get_term("mob")


def frame(env, noise=False):
    d = env.scene["robot"].data
    cmd = command(env)
    g = d.projected_gravity_b
    q = d.joint_pos_biased - d.default_joint_pos
    dq = d.joint_vel
    if noise:
        g = g + torch.empty_like(g).uniform_(-.05, .05)
        q = q + torch.empty_like(q).uniform_(-.01, .01)
        dq = dq + torch.empty_like(dq).uniform_(-.5, .5)
    return torch.cat((g, q, .05*dq, cmd.buf * cmd.obs_scale,
                      env.action_manager.action, (math.tau*cmd.feet).sin()), dim=1)


def privileged(env):
    cmd = command(env)
    d = env.scene["robot"].data
    friction = env.sim.model.geom_friction[:, cmd.foot_geom, 0].expand(env.num_envs)
    return torch.cat((d.root_link_lin_vel_b, friction[:, None]), 1)


def critic(env):
    d = env.scene["robot"].data
    return torch.cat((frame(env), d.root_link_ang_vel_b, d.root_link_pos_w[:, 2:3],
                      (env.scene["feet"].data.found > 0).float(), privileged(env)), dim=1)


def fallen(env):
    d = env.scene["robot"].data
    return ((d.projected_gravity_b[:, 2] > 0.) | (d.root_link_pos_w[:, 2] < .085)
            | (env.scene["body_ground"].data.found[:, :3] > 0).any(1))


def raibert(cmd, d):
    # Linearize yaw-induced motion at each nominal footprint in the heading frame.
    vx, vy, yaw = cmd.buf[:, :3].split(1, dim=1)
    x0 = .1934 * cmd.front
    y0 = .5 * cmd.buf[:, 9:10] * cmd.left
    time = ((cmd.feet-.5).abs()-.25) / cmd.buf[:, 6:7]
    x_des = x0 + (vx-yaw*y0)*time
    y_des = y0 + (vy+yaw*x0)*time
    w, x, y, z = d.root_link_quat_w.unbind(1)
    heading = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))[:, None]
    dx, dy = (d.site_pos_w[:, cmd.site_ids, :2] - d.root_link_pos_w[:, None, :2]).unbind(2)
    ex = heading.cos()*dx + heading.sin()*dy - x_des
    ey = heading.cos()*dy - heading.sin()*dx - y_des
    return (ex.square() + ey.square()).sum(1)


def compose(task, cost, dt):
    # The release uses sigma_rew_neg as a divisor on the integrated penalties.
    return task * torch.exp(-cost * (dt/.02))


class MoBReward:
    def __init__(self, cfg, env):
        self.last_vel = torch.zeros_like(env.scene["robot"].data.joint_vel)

    def reset(self, env_ids=None):
        self.last_vel[env_ids] = 0.

    def __call__(self, env):
        d = env.scene["robot"].data
        cmd = command(env)
        b = cmd.buf
        lin = torch.exp(-(d.root_link_lin_vel_b[:, :2]-b[:, :2]).square().sum(1)/.25)
        yaw = torch.exp(-(d.root_link_ang_vel_w[:, 2]-b[:, 2]).square()/.25)
        stance = contact_probability(cmd.feet)
        v2 = d.site_lin_vel_w[:, cmd.site_ids].square()
        f2 = env.scene["feet"].data.force.square().sum(2)
        swing_force = ((1-stance) * (1-torch.exp(-f2/100.))).mean(1)
        stance_vel = (stance * (1-torch.exp(-v2.sum(2)/10.))).mean(1)
        cmd.instant = torch.stack((lin, yaw, 1-swing_force, 1-stance_vel), 1)
        cmd.scores.add_(cmd.instant)
        cmd.count.add_(1)

        swing = (1 - (cmd.feet-.75).abs()*4).relu()
        z = d.site_pos_w[:, cmd.site_ids, 2] - .022
        clearance = ((1-stance) * (z-swing*b[:, 10:11]).square()).sum(1)
        height = (d.root_link_pos_w[:, 2]-b[:, 7]).square()
        pitch = (d.projected_gravity_b[:, 0]-b[:, 8].sin()).square()
        roll = d.projected_gravity_b[:, 1].square()
        slip = ((f2 > 1.) * v2[:, :, :2].sum(2)).sum(1)
        collision = (env.scene["body_ground"].data.found > 0).float().sum(1)
        acc = ((d.joint_vel-self.last_vel)/env.step_dt).square().sum(1)
        self.last_vel.copy_(d.joint_vel)
        a = env.action_manager
        rate = (a.action-a.prev_action)*cmd.scale
        jerk = (a.action-2*a.prev_action+a.prev_prev_action)*cmd.scale

        # Per-second rates. mjlab integrates the positive task reward once.
        style = (4*(swing_force+stance_vel) + 10*height + 5*(pitch+roll)
                 + 10*raibert(cmd, d) + 30*clearance)
        fixed = (.02*d.root_link_lin_vel_w[:, 2].square()
                 + .001*d.root_link_ang_vel_b[:, :2].square().sum(1)
                 + .04*slip + collision + 10*mdp.joint_pos_limits(env)
                 + .0001*mdp.joint_torques_l2(env) + .0001*mdp.joint_vel_l2(env)
                 + 2.5e-7*acc + .1*(rate.square()+jerk.square()).sum(1))
        return compose(lin + .5*yaw, style+fixed, env.step_dt)


def metric(env, index):
    return command(env).instant[:, index]


def coverage(env):
    cmd = command(env)
    return (cmd.grid.weights > 0).float().mean().expand(env.num_envs)
