"""PyGame gamepad / pynput keyboard input and velocity arrows for MuJoCo Sim2Sim."""
from dataclasses import dataclass

import mujoco
import numpy as np

# pygame (SDL) raw joystick button numbers, matching the standard Xbox layout.
BTN_A, BTN_B, BTN_X, BTN_Y, BTN_LB, BTN_RB, BTN_START = 0, 1, 2, 3, 4, 5, 7
MODE_INPUTS = ((BTN_A, "0", 0), (BTN_Y, "1", 1), (BTN_X, "2", 2))


@dataclass
class Pad:
    name: str
    axes: tuple  # left x, left y, right x
    buttons: set


def _key_name(key, keyboard):
    if key == keyboard.Key.space:
        return " "
    char = getattr(key, "char", None)
    return char.lower() if char else None


class InputReader:
    """Poll a pygame joystick and a pynput keyboard listener each frame."""

    def __init__(self):
        import pygame
        from pynput import keyboard

        self._pygame = pygame
        self._keyboard = keyboard
        pygame.init()
        pygame.joystick.init()
        self.joystick = None
        self.held = set()
        self._listener = keyboard.Listener(on_press=self._press, on_release=self._release)
        self._listener.daemon = True
        self._listener.start()

    def _press(self, key):
        name = _key_name(key, self._keyboard)
        if name:
            self.held.add(name)

    def _release(self, key):
        name = _key_name(key, self._keyboard)
        if name:
            self.held.discard(name)

    @property
    def keys(self):
        return set(self.held)

    def _open(self):
        pygame = self._pygame
        if self.joystick is not None or pygame.joystick.get_count() <= 0:
            return
        try:
            pad = pygame.joystick.Joystick(0)
            pad.init()
        except pygame.error:
            return
        self.joystick = pad

    def read_pad(self):
        pygame = self._pygame
        pygame.event.pump()
        if self.joystick is not None and pygame.joystick.get_count() <= 0:
            self.joystick = None
        self._open()
        pad = self.joystick
        if pad is None:
            return None
        naxes, nbtn = pad.get_numaxes(), pad.get_numbuttons()
        left_x = pad.get_axis(0) if naxes > 0 else 0.
        left_y = pad.get_axis(1) if naxes > 1 else 0.
        right_x = pad.get_axis(3) if naxes > 3 else (pad.get_axis(2) if naxes > 2 else 0.)
        buttons = {i for i in range(nbtn) if pad.get_button(i)}
        return Pad(pad.get_name(), (left_x, left_y, right_x), buttons)


class Controls:
    """Support choices latch on press. Velocity always returns to zero at neutral."""

    def __init__(self, limits, deadzone=.12, gears=(.5, 1.)):
        self.limits = np.asarray(limits, dtype=float)
        self.deadzone = deadzone
        self.gears = tuple(gears)
        self.gear_idx = len(self.gears) - 1
        self.device = None
        self.previous = set()
        self.reset()

    @property
    def effective_limits(self):
        # Rows hold per-mode limits. A single row applies to every mode.
        limits = (self.limits[self.mode] if self.limits.ndim == 2 else self.limits).copy()
        limits[0] *= self.gears[self.gear_idx]
        return limits

    def reset(self):
        self.mode = 0
        self.block = True
        self.velocity = np.zeros(3)

    def _change_gear(self, delta):
        idx = min(max(self.gear_idx + delta, 0), len(self.gears) - 1)
        if idx == self.gear_idx:
            return
        self.gear_idx = idx
        limits = self.effective_limits
        print(f"\n[gear] vx={limits[0]:.2f} m/s, vy={limits[1]:.2f} m/s, "
              f"yaw={limits[2]:.2f} rad/s")
        self.velocity = np.clip(self.velocity, -limits, limits)

    def update(self, pad, keys, dt):
        device = pad.name if pad else None
        if self.device != device:
            self.block = True
            self.device = device
            self.previous.clear()
            print(f"Input: {device or 'keyboard only'}. Center sticks to enable motion.")

        # pygame button numbers and printable characters are disjoint.
        down = set(keys) | (pad.buttons if pad else set())
        pressed = down - self.previous
        self.previous = down
        if pressed & {BTN_START, "r"}:
            self.reset()
            return True
        for button, key, mode in MODE_INPUTS:
            if pressed & {button, key}:
                self.mode = mode
                limits = self.effective_limits
                self.velocity = np.clip(self.velocity, -limits, limits)
                break
        if pressed & {BTN_RB, "]"}:
            self._change_gear(+1)
        if pressed & {BTN_LB, "["}:
            self._change_gear(-1)

        axes = np.zeros(3)
        if pad:
            lx, ly, rx = pad.axes
            raw = np.array([-ly, -lx, -rx])
            axes = np.sign(raw) * np.clip((abs(raw) - self.deadzone) / (1 - self.deadzone), 0, 1)
        for i, (pos, neg) in enumerate((("w", "s"), ("a", "d"), ("q", "e"))):
            if pos in keys or neg in keys:
                axes[i] = int(pos in keys) - int(neg in keys)
        stop = bool(down & {BTN_B, " "})
        if stop or not np.isfinite(axes).all():
            self.block = True
        elif not axes.any():
            self.block = False
        if self.block:
            self.velocity.fill(0.)
        else:
            # Limit acceleration on deflection. Neutral stops immediately.
            limits = self.effective_limits
            change = limits * (dt / .20)
            self.velocity += np.clip(limits * axes - self.velocity, -change, change)
            self.velocity[axes == 0] = 0.
        return False


def _add_arrow(geom_elem, pos, vec, rgba, scale=.7):
    vel_norm = np.linalg.norm(vec)
    display_norm = min(vel_norm * scale, 1.0)
    if display_norm < .10:
        mujoco.mjv_initGeom(
            geom_elem, type=mujoco.mjtGeom.mjGEOM_NONE, size=[0, 0, 0], pos=pos,
            mat=np.eye(3).flatten(), rgba=[0, 0, 0, 0])
        return
    target_quat = np.zeros(4)
    mujoco.mju_quatZ2Vec(target_quat, vec / vel_norm)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, target_quat)
    mujoco.mjv_initGeom(
        geom_elem, type=mujoco.mjtGeom.mjGEOM_ARROW, size=[.02, .02, display_norm],
        pos=pos, mat=mat, rgba=rgba)


def draw_arrows(viewer, data, cmd):
    """Draw the target velocity (green) and actual velocity (blue) in user_scn."""
    viewer.user_scn.ngeom = 0
    base_quat = data.qpos[3:7]
    offset = np.zeros(3)
    mujoco.mju_rotVecQuat(offset, np.array([0., 0., .2]), base_quat)
    start = data.qpos[:3] + offset

    target_world = np.zeros(3)
    mujoco.mju_rotVecQuat(target_world, np.array([cmd[0], cmd[1], 0.]), base_quat)

    neg_quat = np.zeros(4)
    mujoco.mju_negQuat(neg_quat, base_quat)
    vel_body = np.zeros(3)
    mujoco.mju_rotVecQuat(vel_body, data.qvel[:3], neg_quat)
    actual_world = np.zeros(3)
    mujoco.mju_rotVecQuat(actual_world, np.array([vel_body[0], vel_body[1], 0.]), base_quat)

    _add_arrow(viewer.user_scn.geoms[0], start, target_world, [0., 1., 0., 1.])
    _add_arrow(viewer.user_scn.geoms[1], start, actual_world, [0., 0., 1., 1.])
    viewer.user_scn.ngeom = 2
