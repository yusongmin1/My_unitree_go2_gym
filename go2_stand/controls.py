"""GLFW gamepad and keyboard input for the native MuJoCo viewer."""
from dataclasses import dataclass
import time
import glfw
import mujoco as mj
import numpy as np


@dataclass
class Pad:
    name: str
    axes: tuple
    buttons: set


def read_pad(preferred=None):
    ids = range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1) if preferred is None else [preferred]
    glfw.poll_events()
    for jid in ids:
        if not glfw.joystick_present(jid) or not glfw.joystick_is_gamepad(jid):
            continue
        state = glfw.get_gamepad_state(jid)
        if state is None:
            continue
        name = glfw.get_gamepad_name(jid)
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        return Pad(f"#{jid} {name}", tuple(state.axes[:4]),
                   {i for i, down in enumerate(state.buttons) if down})
    return None


class Controls:
    """Support choices latch on press. Velocity always returns to zero at neutral."""

    def __init__(self, limits, deadzone):
        self.limits = np.asarray(limits)
        self.deadzone = deadzone
        self.device = None
        self.previous = set()
        self.reset()

    def reset(self):
        self.mode = 0
        self.block = True
        self.velocity = np.zeros(3)

    def update(self, pad, keys, dt):
        device = pad.name if pad else None
        if self.device != device:
            self.block = True
            self.device = device
            self.previous.clear()
            print(f"Input: {device or 'keyboard only'}. Center sticks to enable motion.")

        # GLFW button numbers and printable-key codes are disjoint.
        down = keys | (pad.buttons if pad else set())
        pressed = down - self.previous
        self.previous = down
        if pressed & {glfw.KEY_R, glfw.GAMEPAD_BUTTON_START}:
            self.reset()
            return True
        for mode, button in enumerate((glfw.GAMEPAD_BUTTON_A, glfw.GAMEPAD_BUTTON_Y,
                                       glfw.GAMEPAD_BUTTON_X)):
            if pressed & {button, glfw.KEY_0 + mode}:
                self.mode = mode
                break

        axes = np.zeros(3)
        if pad:
            lx, ly, rx, _ = pad.axes
            raw = np.array([-ly, -lx, -rx])
            axes = np.sign(raw) * np.clip((abs(raw) - self.deadzone) / (1 - self.deadzone), 0, 1)
        for i, (pos, neg) in enumerate((("W","S"), ("A","D"), ("Q","E"))):
            if ord(pos) in keys or ord(neg) in keys:
                axes[i] = int(ord(pos) in keys) - int(ord(neg) in keys)
        stop = bool(down & {glfw.KEY_SPACE, glfw.GAMEPAD_BUTTON_B})
        if stop or not np.isfinite(axes).all():
            self.block = True
        elif not axes.any():
            self.block = False
        if self.block:
            self.velocity.fill(0.)
        else:
            # Limit acceleration on deflection. Neutral stops immediately.
            change = self.limits * (dt / .20)
            self.velocity += np.clip(self.limits * axes - self.velocity, -change, change)
            self.velocity[axes == 0] = 0.
        return False


def run_window(sim, controls, preferred, modes, hidden=False):
    if hidden:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    window = glfw.create_window(1200, 760, "Go2  |  Native MuJoCo  |  " + sim.checkpoint.name, None, None)
    if not window:
        raise RuntimeError("Failed to create GLFW window")
    glfw.make_context_current(window)
    glfw.swap_interval(0)
    m, d = sim.model, sim.data
    context = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_150)
    scene = mj.MjvScene(m, maxgeom=2000)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 115., -16., 1.85
    camera.lookat[:] = (0., 0., .39)
    last_cursor = glfw.get_cursor_pos(window)

    def drag(win, x, y):
        nonlocal last_cursor
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT):
            camera.azimuth -= (x - last_cursor[0]) * .35
            camera.elevation = np.clip(camera.elevation - (y - last_cursor[1]) * .3, -89., -2.)
        last_cursor = x, y

    def zoom(win, dx, dy):
        camera.distance = np.clip(camera.distance * .9**dy, .75, 8.)

    glfw.set_cursor_pos_callback(window, drag)
    glfw.set_scroll_callback(window, zoom)
    print("South/A/0: quad | North/Y/1: rear | West/X/2: front | East/B/Space: zero")
    print("Left stick/WASD: move | Right stick/QE: turn | Start/R: reset | Esc: exit")
    deadline = time.monotonic()
    frames = 0
    try:
        while not glfw.window_should_close(window):
            pad = read_pad(preferred)
            if glfw.get_key(window, glfw.KEY_ESCAPE):
                break
            keys = {ord(key) for key in "012WASDQER " if glfw.get_key(window, ord(key))}
            if controls.update(pad, keys, sim.dt):
                sim.reset()
            sim.step(controls.mode, controls.velocity)
            if sim.fallen():
                print("Fall detected. Resetting to quadruped.")
                controls.reset()
                sim.reset()

            camera.lookat[:2] += .12 * (d.qpos[:2] - camera.lookat[:2])
            width, height = glfw.get_framebuffer_size(window)
            if width and height:
                rect = mj.MjrRect(0, 0, width, height)
                mj.mjv_updateScene(m, d, opt, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
                mj.mjr_render(rect, scene, context)
                velocity = "  ".join(f"{v:+.2f}" for v in controls.velocity)
                actual = "  ".join(f"{v:+.2f}" for v in sim.twist())
                t = sim.term.command[0, 6].item()
                status = "CENTER STICKS" if controls.block else (controls.device or "Keyboard")
                hud = (f"Target  {modes[controls.mode]}    Blend  {t:+.2f}    {status}\n"
                       f"Cmd    {velocity}    vx / vy / yaw\n"
                       f"Actual  {actual}    m/s, m/s, rad/s")
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                               rect, hud, "", context)
                help_text = ("A / 0  Quad     Y / 1  Rear     X / 2  Front     B / Space  Zero\n"
                             "WASD  Move     Q/E  Turn     Start / R  Reset     Esc  Exit")
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                               rect, help_text, "", context)
                glfw.swap_buffers(window)
            frames += 1
            if hidden and frames == 20:
                if not width or not height:
                    raise RuntimeError("Empty framebuffer")
                print(f"Rendered {frames} frames at {width}x{height}, input={controls.device}")
                break
            deadline += sim.dt
            now = time.monotonic()
            if deadline < now - .1:
                deadline = now
            time.sleep(max(0., deadline - now))
    finally:
        context.free()
        glfw.destroy_window(window)
