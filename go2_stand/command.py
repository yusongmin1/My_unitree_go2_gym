"""Mode 0 = four feet, 1 = rear support, 2 = front support."""
from dataclasses import dataclass
import math
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from . import LEGS


@dataclass(kw_only=True)
class SwitchCfg(CommandTermCfg):
    frequency: float = 1.8
    transition_s: float = .8
    zero_fraction: float = .35
    max_speed: tuple[float, float, float] = (.55, .3, .8)
    ramp_steps: int = 48000

    def build(self, env):
        return SwitchCommand(self, env)


class SwitchCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.manual = None
        self.buf = torch.zeros(self.num_envs, 9, device=self.device)
        self.buf[:, 3] = 1
        self.phase = torch.zeros_like(self.time_left)
        self.speed = torch.tensor(cfg.max_speed, device=self.device)
        self.codes = torch.eye(3, device=self.device)
        self.legs = torch.tensor([1., -1., -1., 1.], device=self.device)
        self.front = torch.tensor([True, True, False, False], device=self.device)
        self.site_ids = env.scene["robot"].find_sites(LEGS, preserve_order=True)[0]
        # Nominal loaded PD targets, interpolated through push-off and catch.
        # Rows run from front support through all fours to rear support.
        # Sagittal push-off points re-optimized with zero hip abduction.
        # Leave small lateral corrections to the joint residual policy.
        def pose(front, rear):
            return [0., *front] * 2 + [0., *rear] * 2

        free = (1.15, -2.15)
        quad = (.83, -1.54)
        self.table = torch.tensor([
            pose((-.505, -1.38), free),
            pose((.00333, -1.50553), (1.15080, -1.93365)),
            pose((.32039, -1.54674), (-.04369, -.91241)),
            pose((.84222, -1.69829), (.89195, -.86283)),
            pose(quad, quad),
            pose((.84888, -1.04089), (.49843, -1.58866)),
            pose((.18795, -.85036), (1.33270, -1.19047)),
            pose((1.50255, -1.59214), (1.49628, -1.35007)),
            pose(free, (2.09, -1.33)),
        ], device=self.device)

    @property
    def command(self):
        # vx, vy, yaw rate, requested mode one-hot, signed transition, sin, cos
        return self.buf

    def _resample_command(self, env_ids):
        first = self.command_counter[env_ids] == 0
        rand = torch.rand(len(env_ids), 7, device=self.device)
        old = self.buf[env_ids, 3:6].argmax(1)
        new = (old + 1 + (rand[:, 0] < .5).long()) % 3
        mode = torch.where(first, 0, new)
        self.buf[env_ids, 3:6] = self.codes[mode]
        # Begin every episode on all four feet, with a short zero-speed lead-in.
        self.phase[env_ids] = torch.where(first, rand[:, 1], self.phase[env_ids])
        self.buf[env_ids, 6] = torch.where(first, 0., self.buf[env_ids, 6])
        self.time_left[env_ids] = torch.where(first, .5 + .9 * rand[:, 2], self.time_left[env_ids])
        ramp = min(1., self._env.common_step_counter / max(self.cfg.ramp_steps, 1))
        scale = (.2 + .8 * ramp) if self.cfg.ramp_steps else 1.
        moving = (~first & (rand[:, 3] >= self.cfg.zero_fraction))[:, None]
        self.buf[env_ids, :3] = (2 * rand[:, 4:] - 1) * self.speed * scale * moving

    def set_command(self, mode, vx=0., vy=0., wz=0., env_ids=None):
        """Hold a command until the next manual command or episode reset."""
        if mode not in (0, 1, 2) or not all(map(math.isfinite, (vx, vy, wz))):
            raise ValueError("Expected mode 0/1/2 and finite velocities")
        ids = slice(None) if env_ids is None else env_ids
        self.time_left[ids] = float("inf")
        self.buf[ids, :3] = self.buf.new_tensor([vx, vy, wz])
        self.buf[ids, 3:6] = self.codes[mode]
        # mjlab caches observations between steps. Refresh after an external edit.
        if hasattr(self._env, "observation_manager"):
            self._env.obs_buf = self._env.observation_manager.compute(update_history=True)

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        with server.gui.add_folder("Go2 command"):
            modes = ("Auto", "Quadruped", "Rear legs", "Front legs")
            selector = server.gui.add_dropdown("Support", modes, initial_value="Auto")
            sliders = [server.gui.add_slider(label, min=-v, max=v, step=.05, initial_value=0.)
                       for label, v in zip(("vx", "vy", "yaw rate"), self.cfg.max_speed)]
            zero = server.gui.add_button("March in place")

            @zero.on_click
            def reset_velocity(event):
                for slider in sliders:
                    slider.value = 0.
        self.manual = (get_env_idx, modes, selector, sliders)

    def _update_metrics(self):
        pass

    def compute(self, dt, env_ids=None):
        if env_ids is None:
            self.phase = (self.phase + self.cfg.frequency * dt) % 1.
            step = dt / self.cfg.transition_s
            target = self.buf[:, 4] - self.buf[:, 5]
            self.buf[:, 6] += (target - self.buf[:, 6]).clamp(-step, step)
        super().compute(dt, env_ids)
        if self.manual is not None and env_ids is None:
            idx_fn, modes, selector, sliders = self.manual
            idx = idx_fn()
            mode = modes.index(selector.value) - 1
            if mode >= 0 and self._env.episode_length_buf[idx].item() > 0:
                self.buf[idx, 3:6] = self.codes[mode]
                self.buf[idx, :3] = self.buf.new_tensor([s.value for s in sliders])
                self.time_left[idx] = self.cfg.resampling_time_range[0]

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        angle = self.phase[ids] * (2 * math.pi)
        self.buf[ids, 7] = angle.sin()
        self.buf[ids, 8] = angle.cos()

    def gait(self):
        t = self.buf[:, 6:7]
        active = torch.where(self.front, t < .42, t > -.42)
        # Diagonal trot. Either surviving pair still alternates left/right.
        wave = self.legs * self.buf[:, 7:8]
        swing = ((wave - .25) / .75).clamp_min(0.)
        return active, swing

    def reference(self):
        position = (self.buf[:, 6] + 1) * 4
        idx = position.long().clamp(0, 7)
        ref = torch.lerp(self.table[idx], self.table[idx + 1], (position - idx)[:, None])
        active, swing = self.gait()
        # Leave the push-off nearly symmetric during load transfer.
        gain = (2 * self.buf[:, 6:7].abs() - 1).square()
        lift = active * swing * gain
        ref[:, 1::3] += .125 * lift
        ref[:, 2::3] -= .25 * lift
        return ref


class ResidualAction(JointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        ref = self._env.command_manager.get_term("cmd").reference()
        self._processed_actions += ref[:, self.target_ids]


@dataclass(kw_only=True)
class ResidualActionCfg(JointPositionActionCfg):
    def build(self, env):
        return ResidualAction(self, env)
