"""Mode 0 = four feet, 1 = rear support, 2 = front support."""
from dataclasses import dataclass
import math
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from . import LEGS
from .motion import Motion, FREQUENCY, TRANSITION_S, MODE_SPEED


@dataclass(kw_only=True)
class SwitchCfg(CommandTermCfg):
    frequency: float = FREQUENCY
    transition_s: float = TRANSITION_S
    # Biped resamples only. Quad zero velocity comes from stand_fraction.
    zero_fraction: float = .35
    stand_fraction: float = .05  # Conditional on sampling quadruped support.
    straight_fraction: float = .40
    turn_fraction: float = .30  # vx + yaw, no lateral command
    quad_initial_speed: tuple[float, float, float] = (.55, .30, .50)
    quad_stage_speed: tuple[float, float, float] = (.55, .30, .80)
    quad_full_steps: int = 120000
    mode_speed: tuple[tuple[float, float, float], ...] = MODE_SPEED
    ramp_steps: int = 48000

    def build(self, env):
        return SwitchCommand(self, env)


class SwitchCommand(Motion, CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.manual = None
        self.buf = torch.zeros(self.num_envs, 9, device=self.device)
        self.buf[:, 3] = 1
        self.phase = torch.zeros_like(self.time_left)
        self.steady_time = torch.zeros_like(self.time_left)
        self.speed = torch.tensor(cfg.mode_speed, device=self.device)
        self.stage_speed = self.speed.clone()
        self.stage_speed[0] = torch.minimum(self.speed[0], self.speed.new_tensor(cfg.quad_stage_speed))
        self.initial_speed = self.stage_speed * .2
        self.initial_speed[0] = torch.minimum(self.stage_speed[0], self.speed.new_tensor(cfg.quad_initial_speed))
        self.codes = torch.eye(3, device=self.device)
        self.site_ids = env.scene["robot"].find_sites(LEGS, preserve_order=True)[0]
        self.init_motion()

    def speed_limits(self):
        # Learn the original speed envelope first, then expand only quadruped speeds.
        if not self.cfg.ramp_steps:
            return self.speed
        step = self._env.common_step_counter
        initial = self.cfg.ramp_steps
        if step < initial:
            return torch.lerp(self.initial_speed, self.stage_speed, step / initial)
        duration = max(1, self.cfg.quad_full_steps - initial)
        return torch.lerp(self.stage_speed, self.speed, min(1., (step - initial) / duration))

    def _resample_command(self, env_ids):
        first = self.command_counter[env_ids] == 0
        rand = torch.rand(len(env_ids), 9, device=self.device)
        old = self.buf[env_ids, 3:6].argmax(1)
        new = (old + 1 + (rand[:, 0] < .5).long()) % 3
        mode = torch.where(first, 0, new)
        # Sample stillness only after selecting support, never override a biped draw.
        stand = (mode == 0) & (rand[:, 7] < self.cfg.stand_fraction)
        self.buf[env_ids, 3:6] = self.codes[mode]
        self.steady_time[env_ids] = 0.
        # Begin every episode on all four feet, with a short zero-speed lead-in.
        self.phase[env_ids] = torch.where(first, rand[:, 1], self.phase[env_ids])
        self.buf[env_ids, 6] = torch.where(first, 0., self.buf[env_ids, 6])
        self.time_left[env_ids] = torch.where(first, .5 + .9 * rand[:, 2], self.time_left[env_ids])
        moving = ~first & ~stand & ((mode == 0) | (rand[:, 3] >= self.cfg.zero_fraction))
        velocity = (2 * rand[:, 4:7] - 1) * self.speed_limits()[mode]
        quad = mode == 0
        velocity[:, 1].masked_fill_(quad & (rand[:, 8] < self.cfg.straight_fraction + self.cfg.turn_fraction), 0.)
        velocity[:, 2].masked_fill_(quad & (rand[:, 8] < self.cfg.straight_fraction), 0.)
        self.buf[env_ids, :3] = velocity * moving[:, None]

    def set_command(self, mode, vx=0., vy=0., wz=0., env_ids=None):
        """Hold a command until the next manual command or episode reset."""
        if mode not in (0, 1, 2) or not all(map(math.isfinite, (vx, vy, wz))):
            raise ValueError("Expected mode 0/1/2 and finite velocities")
        ids = slice(None) if env_ids is None else env_ids
        self.time_left[ids] = float("inf")
        self.buf[ids, :3] = self.buf.new_tensor([vx, vy, wz])
        self.buf[ids, 3:6] = self.codes[mode]
        self._update_command(env_ids)
        # mjlab caches observations between steps. Refresh after an external edit.
        if hasattr(self._env, "observation_manager"):
            self._env.obs_buf = self._env.observation_manager.compute(update_history=True)

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        with server.gui.add_folder("Go2 command"):
            modes = ("Auto", "Quadruped", "Rear legs", "Front legs")
            selector = server.gui.add_dropdown("Support", modes, initial_value="Auto")
            sliders = [server.gui.add_slider(label, min=-v, max=v, step=.05, initial_value=0.)
                       for label, v in zip(("vx", "vy", "yaw rate"), self.speed.amax(0).tolist())]
            zero = server.gui.add_button("Zero velocity")

            @zero.on_click
            def reset_velocity(event):
                for slider in sliders:
                    slider.value = 0.
        self.manual = (get_env_idx, modes, selector, sliders)

    def _update_metrics(self):
        pass

    def at_target_mode(self):
        # Passing through zero during a rear/front swap is not a quadruped hold.
        target = self.buf[:, 4] - self.buf[:, 5]
        return (self.buf[:, 6] - target).abs() < 1e-5

    def compute(self, dt, env_ids=None):
        if env_ids is None:
            # Count only intervals that started at the requested reference.
            self.steady_time = torch.where(self.at_target_mode(), self.steady_time + dt, 0.)
            self.advance(dt, self.cfg.frequency, self.cfg.transition_s)
        super().compute(dt, env_ids)
        if self.manual is not None and env_ids is None:
            idx_fn, modes, selector, sliders = self.manual
            idx = idx_fn()
            mode = modes.index(selector.value) - 1
            if mode >= 0 and self._env.episode_length_buf[idx].item() > 0:
                self.buf[idx, 3:6] = self.codes[mode]
                limit = self.speed[mode]
                velocity = self.buf.new_tensor([s.value for s in sliders])
                self.buf[idx, :3] = torch.maximum(torch.minimum(velocity, limit), -limit)
                self.time_left[idx] = self.cfg.resampling_time_range[0]
                self._update_command(slice(idx, idx + 1))

class ResidualAction(JointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        ref = self._env.command_manager.get_term("cmd").reference()
        self._processed_actions += ref[:, self.target_ids]


@dataclass(kw_only=True)
class ResidualActionCfg(JointPositionActionCfg):
    def build(self, env):
        return ResidualAction(self, env)
