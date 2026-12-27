"""Shared Go2 mechanics and gait math, independent of the training framework."""
from math import pi
from pathlib import Path
import numpy as np
import torch

# Built by scripts/build_reference.py from TO trot clips and AnyFlip stance transitions.
REFERENCE = Path(__file__).with_name("motions") / "stand_reference.npz"
with np.load(REFERENCE) as _ref:
    FREQUENCY = round(float(_ref["frequency"]), 4)
    TRANSITION_S = round(float(_ref["transition_s"]), 4)
    SWING = round(float(_ref["swing"]), 4)
# Time for the stand-up/landing path to switch clips after a reversal mid-transition.
BLEND_S = .25
QUAD_SPEED = (1., .8, 1.)
BIPED_SPEED = (.55, 0., .8)
# vx, vy, yaw rate limits for quad, rear and front support.
MODE_SPEED = (QUAD_SPEED, BIPED_SPEED, BIPED_SPEED)
MAX_SPEED = QUAD_SPEED
ROTOR_INERTIA = 0.000111842
HIP_RATIO = 6.33
CALF_RATIO = HIP_RATIO * 1.92
OMEGA = 2 * pi * 10
HIP_ARMATURE = ROTOR_INERTIA * HIP_RATIO**2
CALF_ARMATURE = ROTOR_INERTIA * CALF_RATIO**2


class Motion:
    def init_motion(self):
        self.legs = torch.tensor([1., -1., -1., 1.], device=self.device)
        self.front = torch.tensor([True, True, False, False], device=self.device)
        with np.load(REFERENCE) as ref:
            data = {k: torch.as_tensor(ref[k], device=self.device)
                    for k in ("gait", "quad", "quad_height", "stance_q", "stance_pitch", "stance_height")}
        # (A0, Ax, Ay, Aw) x phase bin x joint: q = A0 + vx Ax + vy Ay + wz Aw.
        self.gait_table = data["gait"]
        self.quad = data["quad"]
        self.quad_height = data["quad_height"]
        # (rear, front) x (stand-up, landing) x frame, from quadruped (0) to biped (-1).
        self.stance_q = data["stance_q"]
        self.stance_pitch = data["stance_pitch"]
        self.stance_height = data["stance_height"]
        self.rising = torch.ones_like(self.buf[:, 0])

    @property
    def command(self):
        # vx, vy, yaw rate, requested mode one-hot, signed transition, sin, cos
        return self.buf

    def standing(self):
        """Quad hold with zero velocity command: phase frozen, all feet down."""
        return ((self.buf[:, 3] == 1) & (self.buf[:, 6].abs() < 1e-5)
                & (self.buf[:, :3] == 0).all(1))

    def advance(self, dt, frequency=FREQUENCY, transition_s=TRANSITION_S):
        moving = ~self.standing()
        self.phase = torch.where(moving, (self.phase + frequency * dt) % 1., self.phase)
        step = dt / transition_s
        target = self.buf[:, 4] - self.buf[:, 5]
        before = self.buf[:, 6].abs()
        self.buf[:, 6] += (target - self.buf[:, 6]).clamp(-step, step)
        after = self.buf[:, 6].abs()
        # Stand-up clip while moving away from all fours, landing clip on the way back.
        goal = torch.where(after > before, 1., torch.where(after < before, 0., self.rising))
        self.rising += (goal - self.rising).clamp(-dt / BLEND_S, dt / BLEND_S)

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        angle = self.phase[ids] * (2 * pi)
        # Reserve (0, 0) for stillness while retaining the internal phase for restart.
        active = ~self.standing()[ids]
        self.buf[ids, 7] = angle.sin() * active
        self.buf[ids, 8] = angle.cos() * active

    def gait(self):
        t = self.buf[:, 6:7]
        active = torch.where(self.front, t < .42, t > -.42)
        # Diagonal trot: FL/RR lift off at phase 0, FR/RL half a cycle later, as in TO.
        local = (self.phase[:, None] + (1 - self.legs) / 4) % 1.
        swing = torch.where(local < SWING, torch.sin(pi * local / SWING), 0.)
        return active, swing * ~self.standing()[:, None]

    def _stance(self, table):
        """Interpolate a stance-transition table at the current support progress."""
        t = self.buf[:, 6]
        side = (t < 0).long()
        x = t.abs() * (table.shape[2] - 1)
        i = x.long().clamp(max=table.shape[2] - 2)
        f = (x - i).view(-1, *([1] * (table.dim() - 3)))
        path = torch.lerp(table[side, :, i], table[side, :, i + 1], f[:, None])
        w = self.rising.view(-1, *([1] * (path.dim() - 2)))
        return w * path[:, 0] + (1 - w) * path[:, 1]

    def posture(self):
        """Reference base pitch (rad, nose down positive) and height (m)."""
        fade = 1 - self.buf[:, 6].abs()
        height = self._stance(self.stance_height) + fade * (self.quad_height - self.stance_height[0, 0, 0])
        return self._stance(self.stance_pitch), height

    def locomotion(self):
        """TO trot offset from the quadruped pose for the current phase and command."""
        x = self.phase * self.gait_table.shape[1]
        i = x.long() % self.gait_table.shape[1]
        j = (i + 1) % self.gait_table.shape[1]
        coef = torch.lerp(self.gait_table[:, i], self.gait_table[:, j], (x - x.floor())[None, :, None])
        weights = torch.cat((torch.ones_like(self.buf[:, :1]), self.buf[:, :3]), 1)
        return (weights.T[:, :, None] * coef).sum(0) - self.quad

    def reference(self):
        t = self.buf[:, 6:7].abs()
        # Blend the AnyFlip crouch at the quadruped end into the TO standing pose.
        ref = self._stance(self.stance_q) + (1 - t) * (self.quad - self.stance_q[0, 0, 0])
        moving = ~self.standing()[:, None]
        ref = ref + (1 - 2 * t).clamp_min(0.).square() * moving * self.locomotion()
        # Biped marching: lift the supporting legs alternately on the AnyFlip stance pose.
        active, swing = self.gait()
        lift = active * swing * (2 * t - 1).clamp_min(0.).square()
        ref[:, 1::3] += .125 * lift
        ref[:, 2::3] -= .25 * lift
        return ref
