"""MoB commands, contact schedule and independent velocity grids for each gait."""
from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from . import GAITS, OFFSETS, LEGS


def foot_phase(t, offsets):
    # Released implementation, with theta2 = bound, theta3 = pace (FL, FR, RL, RR).
    a, b, c = offsets.unbind(-1)
    return (t[:, None] + torch.stack((a+b+c, b, c, a), -1)) % 1.


def contact_probability(p, sigma=.07):
    def cdf(x):
        return torch.special.ndtr(x / sigma)
    return cdf(p) * cdf(.5-p) + cdf(p-1) * cdf(1.5-p)


class VelocityGrid:
    """Table 8. Update once per successful cell per resampling batch."""
    def __init__(self, device):
        self.weights = torch.zeros(4, 12, 20, device=device)
        self.weights[:, 4:8, 8:12] = 1.
        self.threshold = self.weights.new_tensor([.8, .7, .95, .95])

    def sample(self, gait, u):
        cdf = self.weights.flatten(1).cumsum(1)
        draws = u[:, :1] * cdf[gait, -1:]
        cell = torch.searchsorted(cdf[gait], draws, right=True).squeeze(1).clamp_max(239)
        x = (cell // 20 + u[:, 1]) * .5 - 3
        yaw = (cell % 20 + u[:, 2]) * .5 - 5
        return gait * 240 + cell, x, yaw

    def promote(self, cells, scores, count, finished):
        good = finished & (count >= 50) & (scores >= count[:, None] * self.threshold).all(1)
        wins = torch.zeros_like(self.weights)
        wins.view(-1).scatter_add_(0, cells, good.float())
        neighbors = torch.nn.functional.max_pool2d(wins, 3, stride=1, padding=1)
        self.weights.add_(neighbors.clamp_max(1.), alpha=.2).clamp_max_(1.)


@dataclass(kw_only=True)
class MoBCfg(CommandTermCfg):
    training: bool = True

    def build(self, env):
        return MoB(self, env)


class MoB(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.buf = torch.zeros(self.num_envs, 11, device=self.device)
        self.buf[:, 6:] = self.buf.new_tensor([3., .30, 0., .28, .09])
        self.codes = self.buf.new_tensor(OFFSETS)
        self.low = self.buf.new_tensor([1.5, .10, -.4, .05, .03])
        self.high = self.buf.new_tensor([4., .45, .4, .45, .25])
        self.phase = torch.zeros_like(self.time_left)
        self.feet = torch.zeros_like(self.buf[:, :4])
        self.grid = VelocityGrid(self.device)
        self.cells = torch.zeros_like(self.command_counter, dtype=torch.long)
        self.scores = torch.zeros_like(self.feet)
        self.count = torch.zeros_like(self.time_left)
        self.site_ids = env.scene["robot"].find_sites(LEGS, preserve_order=True)[0]
        geom = env.scene["robot"].find_geoms("FL_foot_collision")[0][0]
        self.foot_geom = int(env.scene["robot"].data.indexing.geom_ids[geom])
        self.obs_scale = self.buf.new_tensor([2., 2., .25, 1., 1., 1., 1., 2., 1., 2., 5.])
        self.scale = self.buf.new_tensor([.125, .25, .25]*4)
        self.instant = torch.zeros_like(self.feet)
        self.front = self.buf.new_tensor([1., 1., -1., -1.])
        self.left = self.buf.new_tensor([1., -1., 1., -1.])
        self.manual = None
        self.fixed = None

    @property
    def command(self):
        return self.buf

    def _resample_command(self, env_ids):
        ids = env_ids
        first = self.command_counter[ids] == 0
        if self.cfg.training:
            self.grid.promote(self.cells[ids], self.scores[ids], self.count[ids], ~first)
        self.count[ids] = 0
        self.scores[ids] = 0
        u = torch.rand(len(ids), 11, device=self.device)
        gait = (4 * u[:, 0]).long()
        cell, vx, yaw = self.grid.sample(gait, u[:, 1:4])
        self.cells[ids] = cell
        self.buf[ids, :3] = torch.stack((vx, 1.2*u[:, 4]-.6, yaw), 1)
        self.buf[ids, 3:6] = self.codes[gait]
        self.buf[ids, 6:] = self.low + u[:, 5:10] * (self.high-self.low)
        self.phase[ids] = torch.where(first, u[:, 10], self.phase[ids])
        if self.fixed is not None:
            self.buf[ids] = self.fixed[ids]
            self.phase[ids] = 0.
            self.time_left[ids] = torch.inf

    def compute(self, dt, env_ids=None):
        if env_ids is None:
            self.phase.add_(self.buf[:, 6] * dt).remainder_(1.)
        super().compute(dt, env_ids)

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        if self.manual is not None:
            idx_fn, selector, sliders = self.manual
            if selector.value != "Auto":
                i = idx_fn()
                self.buf[i, 3:6] = self.codes[GAITS.index(selector.value)]
                values = self.buf.new_tensor([s.value for s in sliders])
                self.buf[i, :3] = values[:3]
                self.buf[i, 6:] = values[3:]
                self.time_left[i] = .1
        self.feet = foot_phase(self.phase, self.buf[:, 3:6])

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        with server.gui.add_folder("Go2 Walk These Ways"):
            gait = server.gui.add_dropdown("Gait", ("Auto", *GAITS), initial_value="Trot")
            controls = [
                ("vx (m/s)", -3., 3., .05, .5), ("vy (m/s)", -.6, .6, .05, 0.),
                ("yaw (rad/s)", -5., 5., .05, 0.), ("Frequency (Hz)", 1.5, 4., .05, 3.),
                ("Height (m)", .10, .45, .01, .30), ("Pitch (rad)", -.4, .4, .01, 0.),
                ("Width (m)", .05, .45, .01, .28), ("Swing (m)", .03, .25, .01, .09)]
            sliders = [server.gui.add_slider(label, min=lo, max=hi, step=step, initial_value=v)
                       for label, lo, hi, step, v in controls]
        self.manual = get_env_idx, gait, sliders
