"""Run an AMP G1 or Go2 .pt or ONNX policy with standalone MuJoCo on CPU."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import threading
import time
from pathlib import Path

import mujoco as mj
import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
  sys.path.insert(0, str(PROJECT / "src"))


from supermimic.go2 import HEIGHT, LIMITS  # noqa: E402

MAX_FORWARD = 3.5
MAX_BACKWARD = 1.5
MAX_LATERAL = 0.5
MAX_YAW = 1.57
SPEED_STEP = 0.5


def axis(value, deadzone):
  """AMP_mjlab's continuous linear response outside the stick deadzone."""
  if abs(value) <= deadzone:
    return 0.0
  fraction = (min(abs(value), 1.0) - deadzone) / (1.0 - deadzone)
  return math.copysign(fraction, value)


def stick_command(x, y, yaw, cap, deadzone=0.0, *, task="g1"):
  # The reference Sim2Sim keeps all three command axes independent.
  if deadzone:
    x, y, yaw = (axis(v, deadzone) for v in (x, y, yaw))
  if task == "go2":
    return -y * cap, -x * LIMITS[1], -yaw * LIMITS[2]
  limit = cap if y <= 0 else cap * (MAX_BACKWARD / MAX_FORWARD)
  return -y * limit, -x * MAX_LATERAL, -yaw * MAX_YAW


def ramp_axis(previous, target, step):
  """Limit sudden increases in deflection, always stop immediately at center."""
  if previous * target < 0:
    previous = 0.0
  return math.copysign(min(abs(target), abs(previous) + step), target)


class Controls:
  """Use pygame only for interactive input, leaving MuJoCo in its own window."""

  def __init__(self, args):
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
    import pygame as pg

    self.pg = pg
    self.deadzone = args.deadzone
    self.task = getattr(args, "task", "g1")
    self.max_cap = LIMITS[0] if self.task == "go2" else MAX_FORWARD
    self.cap = args.max_speed
    self.axes = (args.lateral_axis, args.forward_axis, args.yaw_axis)
    self.ramp_step = 0.02 / args.ramp_time if args.ramp_time else 0.0
    self.next_speed_change = 0.0
    self.stick = (0.0, 0.0, 0.0)
    self.forward = 0.0
    pg.joystick.init()
    self.pad = pg.joystick.Joystick(0) if pg.joystick.get_count() else None
    # As in AMP_mjlab, use SDL's dummy display for a physical controller
    # so the MuJoCo window can have focus without losing joystick events.
    if self.pad and not args.virtual_pad:
      os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pg.display.init()
    self.prev = set()
    self.screen = None
    if self.pad:
      self.pad.init()
      print(
        f"Gamepad {self.pad.get_name()} | axes X/Y/yaw {self.axes} | LB/RB speed | B reset | Y fallen | A+B exit"
      )
    if args.virtual_pad or not self.pad:
      pg.font.init()
      self.screen = pg.display.set_mode((540, 212))
      self.slider = pg.Rect(20, 170, 500, 30)
      pg.display.set_caption(f"{self.task.upper()} | Sim2Sim")
      self.font = pg.font.Font(None, 24)
      print(
        "Focus the control window for WASD / Q E, [ ] speed, R reset, F fallen, Esc exit."
      )

  def poll(self):
    pg, pad = self.pg, self.pad
    reset = fall = quit_now = False
    change = 0
    for event in pg.event.get():
      if event.type == pg.QUIT:
        quit_now = True
      elif event.type == pg.KEYDOWN:
        reset |= event.key == pg.K_r
        fall |= event.key == pg.K_f
        quit_now |= event.key == pg.K_ESCAPE
        change += (event.key == pg.K_RIGHTBRACKET) - (event.key == pg.K_LEFTBRACKET)
      elif (
        event.type == pg.JOYDEVICEREMOVED
        and pad
        and event.instance_id == pad.get_instance_id()
      ):
        self.pad = pad = None
        self.prev.clear()
    x = y = yaw = 0.0
    if pad:

      def read_axis(i):
        return pad.get_axis(i) if i < pad.get_numaxes() else 0.0

      x, y, yaw = map(read_axis, self.axes)
      if pad.get_numhats():
        yaw = pad.get_hat(0)[0] or yaw
      buttons = {i for i in range(pad.get_numbuttons()) if pad.get_button(i)}
      pressed = buttons - self.prev
      self.prev = buttons
      quit_now |= {0, 1} <= buttons
      reset |= 1 in pressed
      fall |= 3 in pressed
      now = time.perf_counter()
      if now >= self.next_speed_change and buttons & {6, 7}:
        change += (7 in buttons) - (6 in buttons)
        self.next_speed_change = now + 0.25
    if change:
      self.cap = min(self.max_cap, max(SPEED_STEP, self.cap + SPEED_STEP * change))
      print(f"Max forward speed {self.cap:.2f} m/s")
    digital = [0, 0, 0]
    mouse_y = None
    if self.screen is not None:
      keys = pg.key.get_pressed()
      digital[0] = keys[pg.K_d] - keys[pg.K_a]
      digital[1] = keys[pg.K_s] - keys[pg.K_w]
      digital[2] = keys[pg.K_e] - keys[pg.K_q]
      mx, my = pg.mouse.get_pos()
      if pg.mouse.get_pressed()[0] and self.slider.collidepoint(mx, my):
        mouse_y = max(-1.0, (self.slider.centerx - mx) / (self.slider.width / 2 - 1))
        mouse_y = min(1.0, mouse_y)
        digital[1] = 0
    self.forward = -y
    # Analog axes go straight to the mapping by default. Only keyboard
    # emulation or an explicit --ramp-time needs state between samples.
    values = [axis(v, self.deadzone) for v in (x, y, yaw)]
    if mouse_y is not None:
      values[1] = mouse_y
    for i, key in enumerate(digital):
      if key or self.ramp_step:
        values[i] = ramp_axis(
          self.stick[i], key or values[i], 0.02 if key else self.ramp_step
        )
    self.stick = tuple(values)
    return stick_command(*self.stick, self.cap, task=self.task), reset, fall, quit_now

  def hud(self, sim, vx):
    if self.screen is None:
      return
    self.screen.fill((20, 25, 37))
    x, y, w = sim.command
    lines = [
      f"Command   x {x:+.2f}    y {y:+.2f}    yaw {w:+.2f}       cap {self.cap:.1f} m/s",
      f"Measured   vx {vx:+.2f} m/s     height {sim.data.qpos[2]:.2f} m    {'FALLEN' if sim.fallen else ''}",
      "W/S forward/back    A/D strafe    Q/E turn    [ ] speed",
      "R reset     F fallen pose     Esc exit",
      "Hold and drag below     reverse        0        forward",
    ]
    for i, line in enumerate(lines):
      self.screen.blit(
        self.font.render(line, True, (117, 224, 224) if i == 1 else (235, 241, 249)),
        (14, 12 + 32 * i),
      )
    pg = self.pg
    bar = self.slider
    pg.draw.rect(self.screen, (54, 65, 85), bar, border_radius=6)
    pg.draw.line(self.screen, (235, 241, 249), bar.midtop, bar.midbottom, 2)
    knob = (bar.centerx - round(self.stick[1] * bar.width / 2), bar.centery)
    pg.draw.circle(self.screen, (117, 224, 224), knob, 10)
    pg.display.flip()


def draw_arrows(scene, sim):
  scene.ngeom = 0
  R = sim.rotation()
  cmd = sim.command
  v = R.T @ sim.data.qvel[:3]
  for z, vec, color in [
    (1.0, R @ [cmd[0], cmd[1], 0], (0.2, 0.3, 1.0, 0.8)),
    (1.0, [0, 0, cmd[2]], (0.2, 0.8, 0.2, 0.8)),
    (0.8, R @ [v[0], v[1], 0], (0, 0.8, 1.0, 0.9)),
    (0.8, [0, 0, sim.data.qvel[5]], (0.4, 1.0, 0.5, 0.9)),
  ]:
    if scene.ngeom >= scene.maxgeom or np.linalg.norm(vec) < 1e-4:
      continue
    base = sim.data.qpos[:3] + [0, 0, z * (0.55 if sim.go2 else 1)]
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    kind = mj.mjtGeom.mjGEOM_ARROW
    mj.mjv_initGeom(
      geom,
      kind,
      np.zeros(3),
      np.zeros(3),
      np.eye(3).ravel(),
      np.array(color, np.float32),
    )
    mj.mjv_connector(geom, kind, 0.015, base, base + np.asarray(vec) * 0.5)


def parse_args(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--task", choices=["g1", "go2"], default="g1")
  p.add_argument(
    "--policy",
    "--checkpoint",
    type=Path,
    default=None,
  )
  p.add_argument(
    "--amp-root",
    type=Path,
    default=os.getenv("AMP_MJLAB_ROOT", "~/lab/CodeGeeXProjects/AMP_mjlab"),
  )
  p.add_argument("--xml", type=Path)
  p.add_argument(
    "--export-onnx",
    type=Path,
    help="Export the selected .pt actor with joint metadata and exit",
  )
  p.add_argument("--gamepad", action=argparse.BooleanOptionalAction, default=None)
  p.add_argument(
    "--virtual-pad",
    action="store_true",
    help="Enable keyboard and mouse HUD, also automatic without a controller",
  )
  p.add_argument("--lateral-axis", type=int, default=0)
  p.add_argument("--forward-axis", type=int, default=1)
  p.add_argument("--yaw-axis", type=int, default=3)
  p.add_argument("--max-speed", type=float)
  p.add_argument("--deadzone", type=float, default=0.15)
  p.add_argument(
    "--ramp-time",
    type=float,
    default=0.0,
    help="Optional rise time in seconds, default 0 for direct analog input",
  )
  p.add_argument(
    "--command",
    type=float,
    nargs=3,
    metavar=("VX", "VY", "YAW"),
    help="Fixed command instead of interactive input",
  )
  p.add_argument("--mode", choices=["walk", "recovery"], default="walk")
  p.add_argument("--initial-height", type=float)
  p.add_argument("--sim-dt", type=float, default=0.005)
  p.add_argument("--decimation", type=int, default=4)
  p.add_argument(
    "--delay",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Random motor delay of 0-3 physics steps",
  )
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--headless", action="store_true")
  p.add_argument(
    "--steps", type=int, help="Number of policy steps, default 500 headless"
  )
  p.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=None)
  p.add_argument("--log-interval", type=float, default=1.0)
  args = p.parse_args(argv)
  go2 = args.task == "go2"
  max_cap = LIMITS[0] if go2 else MAX_FORWARD
  if args.max_speed is None:
    args.max_speed = max_cap
  if args.initial_height is None:
    args.initial_height = HEIGHT if go2 else 0.78
  if args.policy is None:
    args.policy = (
      PROJECT / "logs" / ("amp_go2" if go2 else "amp_g1_motion") / "latest.pt"
    )
  if go2 and args.command and np.any(np.abs(args.command) > LIMITS):
    p.error("Go2 command exceeds the (2 m/s, 1 m/s, 2 rad/s) limits")
  args.amp_root = args.amp_root.expanduser().resolve()
  args.policy = args.policy.expanduser().resolve()
  args.xml = (
    (
      args.xml
      or args.amp_root
      / f"src/assets/robots/unitree_{args.task}/xmls/scene_{args.task}.xml"
    )
    .expanduser()
    .resolve()
  )
  if not args.policy.is_file() or args.policy.suffix.lower() not in (".pt", ".onnx"):
    p.error(f"Expected a .pt or .onnx file at {args.policy}")
  if args.export_onnx:
    args.export_onnx = args.export_onnx.expanduser()
    if (
      args.policy.suffix.lower() != ".pt" or args.export_onnx.suffix.lower() != ".onnx"
    ):
      p.error("--export-onnx requires .pt input and .onnx output")
  elif not args.xml.is_file():
    p.error(f"Missing scene {args.xml}, set --amp-root or --xml")
  if args.virtual_pad and (args.headless or args.gamepad is False or args.command):
    p.error("--virtual-pad requires interactive mode")
  if args.gamepad and (args.headless or args.command):
    p.error("Use --gamepad without --headless or --command")
  if (
    args.decimation < 1
    or args.sim_dt <= 0
    or not math.isclose(args.sim_dt * args.decimation, 0.02)
  ):
    p.error("AMP requires --sim-dt times --decimation = 0.02 seconds")
  if args.steps is not None and args.steps < 1:
    p.error("--steps must be positive")
  if not (
    0 <= args.deadzone < 1
    and SPEED_STEP <= args.max_speed <= max_cap
    and min(args.lateral_axis, args.forward_axis, args.yaw_axis) >= 0
    and 0 <= args.ramp_time < math.inf
  ):
    p.error("Invalid deadzone, speed cap, axis or ramp time")
  if (
    not np.isfinite(
      [args.initial_height, args.log_interval, *(args.command or [])]
    ).all()
    or args.log_interval <= 0
  ):
    p.error("Expected finite values and a positive log interval")
  if args.gamepad is None:
    args.gamepad = not (args.headless or args.command)
  if args.realtime is None:
    args.realtime = not args.headless
  if args.headless and args.steps is None:
    args.steps = 500
  return args


def run(args):
  from supermimic.sim2sim import G1Sim2Sim, Go2Sim2Sim, checkpoint_policy, onnx_policy

  print(f"Policy {args.policy}")
  if args.policy.suffix.lower() == ".onnx":
    policy = onnx_policy(args.policy, args.amp_root, task=args.task)
  else:
    policy = checkpoint_policy(
      args.policy, args.amp_root, args.export_onnx, task=args.task
    )
    if args.export_onnx:
      return
  cls = Go2Sim2Sim if args.task == "go2" else G1Sim2Sim
  sim = cls(
    args.xml,
    policy,
    dt=args.sim_dt,
    decimation=args.decimation,
    delay=args.delay,
    seed=args.seed,
  )
  sim.command[:] = args.command or (0, 0, 0)
  print(
    f"{args.task.upper()}    PD {sim.dof}    {sim.history.size} observations    50 Hz    physics {1 / args.sim_dt:g} Hz    delay {args.delay}"
  )
  with contextlib.ExitStack() as stack:
    controls = Controls(args) if args.gamepad else None
    if controls:
      stack.callback(controls.pg.quit)
    viewer = None
    if not args.headless:
      from mujoco import viewer as mjv

      viewer = stack.enter_context(mjv.launch_passive(sim.model, sim.data))
      viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
      viewer.cam.trackbodyid = sim.model.body("trunk" if sim.go2 else "pelvis").id
      viewer.cam.distance = 1.8 if sim.go2 else 3.5
      viewer.cam.azimuth = 120
      viewer.cam.elevation = -10

    sim.reset(args.initial_height, args.amp_root if args.mode == "recovery" else None)
    count = 0
    deadline = time.perf_counter()
    next_log = 0.0
    last_command = sim.command.copy()
    while args.steps is None or count < args.steps:
      if viewer and not viewer.is_running():
        break
      if controls:
        cmd, restart, fall, exit_requested = controls.poll()
        if exit_requested:
          break
        sim.command[:] = cmd
        if restart:
          sim.reset(args.initial_height)
          next_log = 0.0
        elif fall:
          sim.fall(args.amp_root)
      sim.step()
      count += 1
      vx = (sim.rotation().T @ sim.data.qvel[:3])[0]
      state = "FALLEN" if sim.fallen else "UP"
      if viewer:
        with viewer.lock():
          draw_arrows(viewer.user_scn, sim)
        if hasattr(viewer, "set_texts"):
          labels = "Target vx\nActual vx\nPose"
          values = f"{sim.command[0]:+.2f} m/s\n{vx:+.2f} m/s\n{state}"
          if controls:
            labels += "\nStick fwd\nSpeed cap"
            values += f"\n{controls.forward:+.2f}\n{controls.cap:.2f} m/s"
          viewer.set_texts((None, mj.mjtGridPos.mjGRID_TOPRIGHT, labels, values))
        viewer.sync()
      if controls:
        controls.hud(sim, vx)
      if (
        sim.data.time >= next_log
        or count == args.steps
        or (controls and not np.array_equal(sim.command, last_command))
      ):
        last_command[:] = sim.command
        stick = (
          f"stick_fwd={controls.forward:+.3f} cap={controls.cap:.2f} "
          if controls
          else ""
        )
        print(
          f"t={sim.data.time:.2f}s {stick}cmd={sim.command.round(3)} vx={vx:+.3f} m/s h={sim.data.qpos[2]:.3f} m xy={sim.data.qpos[:2].round(3)} {state}",
          flush=True,
        )
        next_log = sim.data.time + args.log_interval
      if args.realtime:
        deadline = max(deadline + sim.control_dt, time.perf_counter())
        time.sleep(max(0.0, deadline - time.perf_counter()))


if __name__ == "__main__":
  existing = set(threading.enumerate())
  try:
    run(parse_args())
  finally:
    for thread in set(threading.enumerate()) - existing:
      if thread.daemon and "launch_internal" in thread.name:
        thread.join(timeout=3)
