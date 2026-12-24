"""Running jump, backflip and sideflip with an edge-triggered maneuver command."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg as Obs
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.termination_manager import TerminationTermCfg as End
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg as Event, requires_model_fields
from mjlab.utils.noise import UniformNoiseCfg
from .agile_data import CLIPS, ROOT, KP, KD, local, read, targets
from .config import base_env, make_runner, training_events
from .objectives import cmd, contacts

HEIGHTS = {"RJ": .52, "RB": .54, "RS": .47}


def height(env):
    data = env.scene["robot"].data
    return data.data.subtree_com[:, data.indexing.root_body_id, 2] - env.scene.env_origins[:, 2]


def feet(env):
    d = env.scene["robot"].data
    pos = d.body_link_pos_w[:, 4::4] - d.root_link_pos_w[:, None]
    return local(d.root_link_quat_w[:, None], pos).flatten(1)


def command(env):
    return cmd(env).command


def privileged(env):
    d = env.scene["robot"].data
    return torch.cat((height(env)[:, None], d.root_link_lin_vel_b), 1)


def state_terms(noise):
    """The 51-dim layout: 42 style dims, 5 command dims, then height and body velocity."""
    def data(field):
        return lambda env: getattr(env.scene["robot"].data, field)
    terms = {"gyro": Obs(func=data("root_link_ang_vel_b")),
             "gravity": Obs(func=data("projected_gravity_b")),
             "joint_pos": Obs(func=data("joint_pos_biased")),
             "joint_vel": Obs(func=data("joint_vel")),
             "feet": Obs(func=feet), "cmd": Obs(func=command), "privileged": Obs(func=privileged)}
    if noise:
        for name, amplitude in (("gyro", .2), ("gravity", .05), ("joint_pos", .01),
                                ("joint_vel", .5)):
            terms[name].noise = UniformNoiseCfg(n_min=-amplitude, n_max=amplitude)
    return terms


@dataclass(kw_only=True)
class AgileCfg(CommandTermCfg):
    skill: str
    guided: bool = True
    curriculum_steps: int = 5000
    residual_floor: float = .6

    def build(self, env):
        return AgileCommand(self, env)


class AgileAction(JointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        t = cmd(self._env)
        if t.cfg.guided:
            # Fade residuals during the rapid push-off. Keep full feedback while running.
            # The floor leaves room to correct for randomized friction, delay and motors.
            gain = torch.maximum(1-t.age/18., (t.age-t.apex-8)/18.).clamp(t.cfg.residual_floor, 1.)
            self._processed_actions *= (gain * .32)[:, None]
        self._processed_actions += t.reference()[:, self.target_ids]


@dataclass(kw_only=True)
class AgileActionCfg(JointPositionActionCfg):
    def build(self, env):
        return AgileAction(self, env)


class AgileCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = env.scene["robot"]
        expected = tuple(f"{leg}_{part}_joint" for leg in ("FL", "FR", "RL", "RR")
                         for part in ("hip", "thigh", "calf"))
        if tuple(robot.joint_names) != expected or len(robot.body_names) != 17:
            raise ValueError("Go2 motion and robot joint/body ordering mismatch")
        if abs(env.step_dt - .02) > 1e-6:
            raise ValueError("Go2 references require a 50 Hz control loop")
        clips = [read(ROOT / f"go2_{name}.npz") for name in CLIPS[cfg.skill]]
        self.ref = torch.stack([targets(c) for c in clips]).to(self.device)
        with np.load(ROOT / "pd_offsets.npz", allow_pickle=False) as offsets:
            delta = torch.as_tensor(offsets[cfg.skill], device=self.device)
            self.ref[0, 34:34+len(delta)] += delta
            if cfg.skill == "RS":
                mirrored = delta.reshape(-1, 4, 3)[:, [1, 0, 3, 2]].clone()
                mirrored[:, :, 0].neg_()
                self.ref[1, 34:34+len(delta)] += mirrored.flatten(1)
        self.style = torch.stack([c["style"] for c in clips]).to(self.device)
        self.nframes = self.ref.shape[1]
        self.apex = int(clips[0]["body_pos_w"][:, 0, 2].argmax())
        self.idle = robot.data.default_joint_pos.clone()
        # One full diagonal stride from the steady portion of each TO recording.
        self.strides = torch.stack([
            targets(read(ROOT / "amp/TO" / f"go2_trot_{direction}_v{speed}.npz"))[42:63]
            for direction in ("forward", "backward") for speed in (.3, .6)
        ]).to(self.device)
        self.buf = torch.zeros(self.num_envs, 5, device=self.device)
        self.age = torch.full_like(self.command_counter, self.nframes)
        self.variant = torch.zeros_like(self.age)
        self.delay = torch.zeros_like(self.age)
        self.falling = torch.zeros_like(self.age, dtype=torch.bool)
        self.start_yaw = torch.zeros_like(self.time_left)
        self.air = torch.zeros(self.num_envs, 4, device=self.device)
        self.manual = torch.zeros_like(self.falling)
        self.use_estimate = False
        self.gui = None
        self.metrics = {name: torch.zeros_like(self.time_left)
                        for name in ("triggers", "height_hits", "peak_height")}

    @property
    def command(self):
        return self.buf

    @property
    def active(self):
        return self.age < self.nframes

    def _resample_command(self, env_ids):
        first = self.command_counter[env_ids] == 0
        ids = env_ids[first]
        self.manual[ids] = False
        self.age[ids] = self.nframes
        self.falling[ids] = False
        self.air[ids] = 0.
        r = torch.rand(len(env_ids), 6, device=self.device)
        ramp = min(1., self._env.common_step_counter / max(1, self.cfg.curriculum_steps))
        if not self.cfg.curriculum_steps:
            ramp = 1.
        jump = r[:, 0] < .8
        speed = (2*r[:, 1:4]-1) * self.buf.new_tensor([.75, .4, 1.])
        speed[:, 0] = torch.where(jump, .2 + .8*r[:, 1], speed[:, 0])
        speed[:, 1:] *= (~jump)[:, None]
        self.buf[env_ids, :3] = speed * (.2 + .8*ramp)
        self.buf[env_ids, 3] = HEIGHTS[self.cfg.skill] - .06*(1-ramp) + .04*(r[:, 4]-.5)
        self.buf[env_ids, 4] = 0.
        self.delay[env_ids] = torch.where(jump, (35 + 45*r[:, 5]).long(), -1)

    def _update_metrics(self):
        self.metrics["peak_height"] = torch.maximum(self.metrics["peak_height"], height(self._env))

    def trigger(self, mask, mirror=None):
        self.age.masked_fill_(mask, 0)
        self.buf[:, 4].masked_fill_(mask, 1.)
        self.falling.masked_fill_(mask, False)
        self.start_yaw = torch.where(mask, self._env.scene["robot"].data.heading_w, self.start_yaw)
        if self.cfg.skill == "RS":
            side = torch.randint_like(self.age, 2) if mirror is None else int(mirror)
            self.variant[:] = torch.where(mask, side, self.variant)
        self.metrics["triggers"] += mask

    def set_command(self, vx=.5, vy=0., wz=0., jump=False, target=None, mirror=False, ids=None):
        """Manual velocity hold and one-shot trigger. Ignore retriggers during recovery."""
        target = HEIGHTS[self.cfg.skill] if target is None else target
        if not all(map(math.isfinite, (vx, vy, wz, target))) or not .36 <= target <= .75:
            raise ValueError("Expected finite speeds and CoM height in [0.36, 0.75] m")
        mask = torch.zeros_like(self.manual)
        mask[slice(None) if ids is None else ids] = True
        self.manual |= mask
        self.time_left[mask] = float("inf")
        self.delay[mask] = -1
        self.buf[mask, :3] = self.buf.new_tensor([vx, vy, wz])
        idle = mask & ~self.active
        self.buf[idle, 3] = target
        if jump:
            self.trigger(idle, mirror)

    def update_signal(self, h):
        reached = (self.buf[:, 4] > 0) & (h >= self.buf[:, 3] - .02)
        self.metrics["height_hits"] += reached
        self.buf[:, 4].masked_fill_(reached | (self.age >= self.apex + 12), 0.)
        self.falling = (self.falling | reached) & self.active & ~contacts(self._env).bool().any(1)

    def _update_command(self, env_ids=None):
        if env_ids is not None:
            return
        self.age.add_(1).clamp_max_(self.nframes)
        self.delay.sub_(1)
        self.trigger(self.delay == 0)
        if not self.use_estimate:
            self.update_signal(height(self._env))
        if self.gui:
            idx, auto, vx, vy, wz, h, mirror, pending = self.gui
            if not auto.value:
                self.set_command(vx.value, vy.value, wz.value, bool(pending), h.value,
                                 mirror.value, idx())
            elif self.manual[idx()]:
                self.manual[idx()] = False
                self.time_left[idx()] = 0.
            pending.clear()

    def create_gui(self, name, server, get_env_idx, **kwargs):
        gui = server.gui
        with gui.add_folder(f"Go2 {self.cfg.skill}"):
            auto = gui.add_checkbox("Auto commands", initial_value=False)
            vx, vy, wz = [gui.add_slider(label, min=-1., max=1., step=.05, initial_value=v)
                          for label, v in (("vx", .5), ("vy", 0.), ("yaw rate", 0.))]
            h = gui.add_slider("CoM height", min=.36, max=.7, step=.01,
                               initial_value=HEIGHTS[self.cfg.skill])
            mirror = gui.add_checkbox("Mirror RS", initial_value=False)
            pending = []
            button = gui.add_button("Trigger " + self.cfg.skill)

            @button.on_click
            def trigger(event):
                pending.append(True)

            self.gui = (get_env_idx, auto, vx, vy, wz, h, mirror, pending)

    def reference(self):
        if not self.cfg.guided:
            return self.idle
        index = self.age.clamp_max(self.nframes - 1)
        ref = self.ref[self.variant, index]
        blend = torch.minimum(self.age, self.nframes - self.age).clamp(0, 12) / 12.
        phase = self._env.episode_length_buf % 21
        vx = self.buf[:, 0]
        base = (vx < 0).long() * 2
        speed = vx.abs() / .3
        stride = torch.lerp(self.strides[base, phase], self.strides[base+1, phase],
                            (speed-1).clamp(0, 1)[:, None])
        gait = torch.lerp(self.idle, stride, speed.clamp_max(1)[:, None])
        return torch.lerp(gait, ref, blend[:, None])


def fallen(env):
    hit = (env.scene["body_ground"].data.found > 0).any(1)
    return hit | (height(env) < .115)


def track(env, yaw):
    d = env.scene["robot"].data
    delta = (d.root_link_ang_vel_b[:, 2:] - cmd(env).command[:, 2:3] if yaw else
             d.root_link_lin_vel_b[:, :2] - cmd(env).command[:, :2])
    return (-delta.square().sum(1) / .25).exp()


def maneuver(env):
    t = cmd(env)
    d = env.scene["robot"].data
    h = height(env)
    signal = t.command[:, 4].bool()
    goal = signal & (h >= t.command[:, 3] - .02)
    diff = torch.where(signal, t.command[:, 3], .29) - h
    vx = d.root_link_lin_vel_b[:, 0].clamp(-.5, 2.)
    proximity = (-diff.square() / .25).exp()
    score = 5 * proximity * torch.where(signal, vx, 1.) + 100 * goal * vx
    gx, gy, gz = d.projected_gravity_b.unbind(1)
    if t.cfg.skill == "RS":
        roll = torch.atan2(-gy, -gz).abs()
        landing = t.falling & contacts(env).bool().any(1)
        angle = d.heading_w - t.start_yaw
        score += (5 * proximity * signal + goal) * roll
        score -= 400 * landing * torch.atan2(angle.sin(), angle.cos()).square()
    else:
        pitch_up = torch.atan2(-gx, -gz)
        pitch = (pitch_up + math.pi/2) % math.pi - math.pi/2
        score += (50 if t.cfg.skill == "RB" else 10) * t.falling * pitch
    return score


def imitation(env):
    t = cmd(env)
    d = env.scene["robot"].data
    ref = t.style[t.variant, (t.age + 1).clamp_max(t.nframes - 1)]
    q = (ref[:, 6:18] - d.joint_pos).square().mean(1)
    rot = (ref[:, 3:6] - d.projected_gravity_b).square().sum(1)
    rate = (ref[:, :3] - d.root_link_ang_vel_b).square().sum(1)
    return torch.where(t.active, (-q/.12 - rot/.5 - rate/36).exp(),
                       (-4*(1+d.projected_gravity_b[:, 2])).exp())


def air_time(env):
    t = cmd(env)
    on = contacts(env).bool()
    value = ((t.air - .5) * on * (t.air > 0)).sum(1)
    t.air = torch.where(on, 0., t.air + env.step_dt)
    return value


def action_rate(env):
    act = env.action_manager
    return ((act.action - act.prev_action) * .35).square().sum(1)


@requires_model_fields("geom_friction")
def ramped_randomization(env, env_ids, feet, steps, friction=(.3, 1.2), nominal=.6):
    """Widen foot friction and actuator lag from nominal to full range over `steps`."""
    ramp = min(1., env.common_step_counter / steps)
    low, high = (nominal + ramp*(bound - nominal) for bound in friction)
    dr.geom_friction(env, env_ids, ranges=(low, high), asset_cfg=feet, operation="abs",
                     shared_random=True)
    for actuator in env.scene["robot"].actuators:
        buffer = actuator._delay_buffer
        if buffer is not None:
            buffer.max_lag = round(ramp * actuator.cfg.delay_max_lag)


def agile_env(skill, play=False):
    cfg = base_env(play)
    cfg.episode_length_s = 15.
    if play:
        cfg.scene.num_envs = 1
    else:
        cfg.events.update(training_events())
        feet = cfg.events.pop("foot_friction").params["asset_cfg"]
        cfg.events["ramped"] = Event(func=ramped_randomization, mode="reset",
                                     params={"feet": feet, "steps": 72000})
    for i, motor in enumerate(cfg.scene.entities["robot"].articulation.actuators):
        motor.stiffness, motor.damping = KP[2*i], KD[2*i]
    cfg.commands = {"cmd": AgileCfg(skill=skill, resampling_time_range=(4.5, 5.5),
                                    curriculum_steps=0 if play else 5000)}
    cfg.actions = {"residual": AgileActionCfg(entity_name="robot", actuator_names=(".*",),
                      use_default_offset=False, scale=.35)}
    # The discriminator and critic read the clean copy.
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=state_terms(True), enable_corruption=not play,
                                     concatenate_terms=True),
        "critic": ObservationGroupCfg(terms=state_terms(False), enable_corruption=False,
                                      concatenate_terms=True)}
    cfg.terminations = {"time": End(func=mdp.time_out, time_out=True), "fall": End(func=fallen)}
    cfg.rewards = {
        "xy": Reward(func=track, weight=20., params={"yaw": False}),
        "yaw": Reward(func=track, weight=10. if skill == "RS" else 6.66, params={"yaw": True}),
        "maneuver": Reward(func=maneuver, weight=1.),
        "air": Reward(func=air_time, weight=50. if skill == "RS" else 5.),
        "imitation": Reward(func=imitation, weight=15.),
        "rate": Reward(func=action_rate, weight=-.25 if skill == "RJ" else -10.),
        "limits": Reward(func=mdp.joint_pos_limits, weight=-5.),
        "fall": Reward(func=mdp.is_terminated, weight=-200.),
    }
    return cfg


def agile_runner(skill):
    cfg = make_runner()
    cfg.experiment_name = f"go2_set_{skill.lower()}"
    cfg.algorithm.class_name = "go2_stand.agile_amp:AgilePPO"
    cfg.actor.distribution_cfg.update(init_std=.3, std_range=(.055, .55))
    cfg.max_iterations = 5000
    cfg.save_interval = 100
    return cfg
