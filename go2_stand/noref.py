"""Stand switch without reference motion, with walk-these-ways gait rewards.

The policy sets joint targets around the default pose. Actions and rewards do
not use the TO/AnyFlip tables: posture targets interpolate linearly with the
transition variable t, and the gait clock only defines the desired contact
schedule and swing height used by the rewards. The AnyFlip biped end frames
only seed initial states for the biped-start curriculum.
"""
from dataclasses import dataclass
from math import pi

import torch
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.reward_manager import RewardTermCfg as Reward

from . import NOREF_ACTION_SCALE, NOREF_EXPERIMENT, NOREF_HIM_EXPERIMENT
from . import objectives as obj
from .command import SwitchCfg, SwitchCommand
from .config import make_env, make_runner
from .motion import SWING

QUAD_HEIGHT = .31
BIPED_HEIGHT = .48
CLEARANCE = .05


@dataclass(kw_only=True)
class NoRefSwitchCfg(SwitchCfg):
    # Episodes that start already standing on the rear or front pair.
    biped_start: float = .25
    # Chance that a quadruped resample switches to a biped mode, ramped to 1.
    biped_switch: float = .2
    biped_ramp_steps: int = 72000

    def build(self, env):
        return NoRefCommand(self, env)


class NoRefCommand(SwitchCommand):
    def switch_probability(self):
        if not self.cfg.biped_ramp_steps:
            return 1.
        f = min(1., self._env.common_step_counter / self.cfg.biped_ramp_steps)
        return self.cfg.biped_switch + (1 - self.cfg.biped_switch) * f

    def _resample_command(self, env_ids):
        first = self.command_counter[env_ids] == 0
        rand = torch.rand(len(env_ids), 12, device=self.device)
        old = self.buf[env_ids, 3:6].argmax(1)
        new = (old + 1 + (rand[:, 0] < .5).long()) % 3
        new = torch.where((old == 0) & (rand[:, 9] >= self.switch_probability()), 0, new)
        start = first & (rand[:, 10] < self.cfg.biped_start)
        mode = torch.where(first, torch.where(start, 1 + (rand[:, 11] < .5).long(), 0), new)
        stand = (mode == 0) & (rand[:, 7] < self.cfg.stand_fraction)
        self.buf[env_ids, 3:6] = self.codes[mode]
        self.steady_time[env_ids] = 0.
        self.phase[env_ids] = torch.where(first, rand[:, 1], self.phase[env_ids])
        signed = torch.where(mode == 1, 1., -1.)
        self.buf[env_ids, 6] = torch.where(start, signed, torch.where(first, 0., self.buf[env_ids, 6]))
        self.rising[env_ids] = torch.where(start, 1., self.rising[env_ids])
        lead_in = first & ~start
        self.time_left[env_ids] = torch.where(lead_in, .5 + .9 * rand[:, 2], self.time_left[env_ids])
        moving = ~lead_in & ~stand & ((mode == 0) | (rand[:, 3] >= self.cfg.zero_fraction))
        velocity = (2 * rand[:, 4:7] - 1) * self.speed_limits()[mode]
        quad = mode == 0
        velocity[:, 1].masked_fill_(quad & (rand[:, 8] < self.cfg.straight_fraction + self.cfg.turn_fraction), 0.)
        velocity[:, 2].masked_fill_(quad & (rand[:, 8] < self.cfg.straight_fraction), 0.)
        self.buf[env_ids, :3] = velocity * moving[:, None]
        if start.any():
            self._place_biped(env_ids[start], mode[start] - 1)

    def _place_biped(self, env_ids, side):
        """Write the AnyFlip biped end pose as the initial state."""
        robot = self._env.scene["robot"]
        q = self.stance_q[side, 0, -1]
        q = q + torch.empty_like(q).uniform_(-.05, .05)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
        half = .5 * self.stance_pitch[side, 0, -1]
        pose = robot.data.root_link_pose_w[env_ids].clone()
        pose[:, 2] = self.stance_height[side, 0, -1] + .02
        pose[:, 3:] = torch.stack((half.cos(), torch.zeros_like(half), half.sin(),
                                   torch.zeros_like(half)), 1)
        robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        robot.write_root_link_velocity_to_sim(torch.zeros_like(pose[:, :6]), env_ids=env_ids)

    def posture(self):
        """Base pitch (nose down positive) and height, linear in t."""
        t = self.buf[:, 6]
        return -.5 * pi * t, QUAD_HEIGHT + (BIPED_HEIGHT - QUAD_HEIGHT) * t.abs()

    def reference(self):
        return self._env.scene["robot"].data.default_joint_pos

    def schedule(self):
        """Supporting legs, desired contact probability and swing height target."""
        active, _ = self.gait()
        local = (self.phase[:, None] + (1 - self.legs) / 4) % 1.
        # Remap to walk-these-ways foot indices: stance [0, .5), swing [.5, 1).
        p = torch.where(local < SWING, .5 + .5 * local / SWING, .5 * (local - SWING) / (1 - SWING))
        moving = ~self.standing()[:, None]
        desired = torch.where(moving, contact_probability(p), 1.)
        swing = 1 - (1 - (2 * p - 1).clamp(0., 1.) * 2).abs()
        return active, desired, CLEARANCE * swing * moving


def contact_probability(p, sigma=.07):
    def cdf(x):
        return torch.special.ndtr(x / sigma)
    return cdf(p) * cdf(.5 - p) + cdf(p - 1) * cdf(1.5 - p)


def _mean(values, active):
    return (values * active).sum(1) / active.sum(1)


def swing_force(env, sigma=100.):
    """tracking_contacts_shaped_force on the supporting legs."""
    active, desired, _ = obj.cmd(env).schedule()
    f2 = env.scene["feet"].data.force.square().sum(2)
    return _mean((1 - desired) * (1 - torch.exp(-f2 / sigma)), active)


def stance_velocity(env, sigma=10.):
    """tracking_contacts_shaped_vel on the supporting legs."""
    term = obj.cmd(env)
    active, desired, _ = term.schedule()
    v2 = env.scene["robot"].data.site_lin_vel_w[:, term.site_ids].square().sum(2)
    return _mean(desired * (1 - torch.exp(-v2 / sigma)), active)


def swing_height(env):
    """feet_clearance_cmd_linear on the supporting legs."""
    active, desired, target = obj.cmd(env).schedule()
    return ((1 - desired) * (obj.clearance(env) - target).square() * active).sum(1)


def rise(env):
    """Fraction of the requested biped pitch reached, never negative."""
    term = obj.cmd(env)
    goal = term.buf[:, 4] - term.buf[:, 5]
    g = env.scene["robot"].data.projected_gravity_b
    pitch = torch.atan2(g[:, 0], -g[:, 2])
    upright = g[:, 1].abs() < .5
    return (pitch / (-.5 * pi * goal).where(goal != 0, 1.)).clamp(0., 1.) * (goal != 0) * upright


def make_noref(play=False, him=False):
    cfg = make_env(play, him)
    cfg.commands = {"cmd": NoRefSwitchCfg(
        resampling_time_range=(3.2, 4.8), ramp_steps=0 if play else 48000,
        biped_start=0. if play else .25, biped_ramp_steps=0 if play else 72000)}
    cfg.actions = {"position": JointPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), use_default_offset=True,
        scale=NOREF_ACTION_SCALE)}
    rewards = cfg.rewards
    del rewards["steps"]
    rewards["hip_neutral"].weight = -5.
    rewards.update({
        "swing_force": Reward(func=swing_force, weight=-4.),
        "stance_velocity": Reward(func=stance_velocity, weight=-4.),
        "swing_height": Reward(func=swing_height, weight=-500.),
        "rise": Reward(func=rise, weight=3.),
    })
    return cfg


def noref_runner(him=False):
    cfg = make_runner(him)
    cfg.experiment_name = NOREF_HIM_EXPERIMENT if him else NOREF_EXPERIMENT
    return cfg
