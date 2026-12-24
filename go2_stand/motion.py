"""Shared Go2 mechanics and gait math, independent of the training framework."""
from math import pi
import torch

FREQUENCY = 1.8
TRANSITION_S = .8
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
        # Nominal loaded PD targets, interpolated through push-off and catch.
        # Rows run from front support through all fours to rear support.
        # Sagittal push-off points re-optimized with zero hip abduction.
        # Leave small lateral corrections to the joint residual policy.
        def pose(front, rear):
            return [0., *front] * 2 + [0., *rear] * 2

        quad = (.83, -1.54)
        self.table = torch.tensor([
            pose((-.75126, -1.39157), (1.27678, -2.12469)),
            pose((-.37114, -1.53481), (.99105, -1.98305)),
            pose((-.51866, -1.61815), (-.30176, -.85122)),
            pose((.97334, -1.65111), (1.10730, -.85)),
            pose(quad, quad),
            pose((.67241, -1.01139), (.01724, -1.61731)),
            pose((.41779, -.85), (1.80064, -1.28394)),
            pose((1.42633, -1.61028), (2.02058, -1.39852)),
            pose((1.25978, -2.25283), (2.06029, -1.30896)),
        ], device=self.device)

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
        self.buf[:, 6] += (target - self.buf[:, 6]).clamp(-step, step)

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
        # Diagonal trot. Either surviving pair still alternates left/right.
        wave = self.legs * self.buf[:, 7:8]
        swing = ((wave - .25) / .75).clamp_min(0.) * ~self.standing()[:, None]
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
