"""Standalone G1 and Go2 MuJoCo control. Only checkpoint loading needs the training stack."""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from supermimic.go2 import HEIGHT, MIN_HEIGHT, fallen_poses, joint_order

DOF = 29
HISTORY = 4
FRAME = 96
OBS = HISTORY * FRAME
GO2_MOTOR_KEYS = ("armature", "effort_limit", "group")
MOTOR_KEYS = (
  "armature",
  "effort_limit",
  "X1",
  "X2",
  "Y1",
  "Y2",
  "Fs",
  "Fd",
  "Va",
  "group",
)
POLICY_KEYS = ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping")


def motor_params(root: Path, names=None, *, task="g1"):
  """Resolve nominal gains in training order, independently of the target XML."""
  if str(root) not in sys.path:
    sys.path.insert(0, str(root))
  if task == "go2":
    from src.assets.robots.unitree_go2.go2_constants import (
      GO2_ARTICULATION,
      GO2_XML,
      INIT_STATE,
    )

    articulation, xml, initial, keys = (
      GO2_ARTICULATION,
      GO2_XML,
      INIT_STATE,
      GO2_MOTOR_KEYS,
    )
  else:
    from src.assets.robots.unitree_g1.g1_constants import (
      G1_ARTICULATION,
      G1_XML,
      KNEES_BENT_KEYFRAME,
    )

    articulation, xml, initial, keys = (
      G1_ARTICULATION,
      G1_XML,
      KNEES_BENT_KEYFRAME,
      MOTOR_KEYS,
    )

  if names is None:
    model = mj.MjModel.from_xml_path(str(xml))
    names = [
      model.joint(i).name
      for i in range(model.njnt)
      if model.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE
    ]
  result = {key: [] for key in (*POLICY_KEYS, *keys)}
  for name in names:
    matches = [
      (i, motor)
      for i, motor in enumerate(articulation.actuators)
      if any(re.fullmatch(pattern, name) for pattern in motor.target_names_expr)
    ]
    if len(matches) != 1:
      raise ValueError(f"Expected one {task} motor for {name}, got {len(matches)}")
    group, motor = matches[0]
    q = next(
      (v for k, v in initial.joint_pos.items() if re.fullmatch(k, name)),
      0.0,
    )
    result["default_joint_pos"].append(q)
    result["action_scale"].append(0.25 * motor.effort_limit / motor.stiffness)
    result["joint_stiffness"].append(motor.stiffness)
    result["joint_damping"].append(motor.damping)
    for key in keys:
      value = group if key == "group" else getattr(motor, key)
      result[key].append(motor.Y1 if value is None else value)
  return list(names), {k: np.array(v, dtype=np.float64) for k, v in result.items()}


def checkpoint_policy(path, root, export=None, *, task="g1"):
  import torch

  from supermimic.envs.amp_world_model import AmpActor

  torch.set_num_threads(1)
  saved = torch.load(path, map_location="cpu", weights_only=True)
  if saved.get("args", {}).get("task", "g1") != task:
    raise ValueError(f"Expected a {task} checkpoint")
  names, params = motor_params(root, task=task)
  for key, field in [
    ("action_offset", "default_joint_pos"),
    ("action_scale", "action_scale"),
  ]:
    if key in saved.get("dynamics", {}):
      val = saved["dynamics"][key].numpy().reshape(-1)
      if not np.allclose(val, params[field], atol=1e-6):
        raise ValueError(
          f"Checkpoint {key} does not match the AMP {task} configuration"
        )
      params[field] = val.astype(np.float64)

  actor = AmpActor(len(names))
  actor.load_state_dict(saved["actor"])

  class Policy(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.actor = actor

    def forward(self, obs):
      return self.actor({"actor": obs})

  policy = Policy().eval()
  print(f"Checkpoint step {saved.get('steps', 'unknown')}")
  if export:
    import onnx

    if export.suffix.lower() != ".onnx" or export.resolve() == path.resolve():
      raise ValueError("Choose an .onnx destination distinct from the checkpoint")
    export.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.onnx.export(
      policy,
      torch.zeros(1, HISTORY * (9 + 3 * len(names))),
      buf,
      input_names=["obs"],
      output_names=["actions"],
      opset_version=17,
      dynamo=False,
    )
    model = onnx.load_model_from_string(buf.getvalue())
    meta = {k: ",".join(map(str, v)) for k, v in params.items()}
    meta.update(
      joint_names=",".join(names),
      task=task,
      history_length=str(HISTORY),
      checkpoint_steps=str(saved.get("steps", "unknown")),
    )
    onnx.helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    onnx.save_model(model, str(export))
    print(f"Exported {export}")

  @torch.inference_mode()
  def predict(obs):
    return policy(torch.from_numpy(obs)).numpy().reshape(-1)

  return predict, names, params


def onnx_policy(path, root, *, task="g1"):
  import onnxruntime as ort

  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
  meta = session.get_modelmeta().custom_metadata_map
  names = [n.strip() for n in meta.get("joint_names", "").split(",") if n.strip()]
  dof = 12 if task == "go2" else DOF
  keys = GO2_MOTOR_KEYS if task == "go2" else MOTOR_KEYS
  if len(names) != dof or meta.get("task", task) != task:
    raise ValueError(f"Expected an AMP {task} ONNX with {dof} joints")
  inputs = session.get_inputs()
  width = HISTORY * (9 + 3 * dof)
  if len(inputs) != 1 or len(inputs[0].shape) != 2 or inputs[0].shape[-1] != width:
    raise ValueError(f"Expected a flat {task} policy with one [1,{width}] input")
  params = {}
  if not all(k in meta for k in keys):
    _, params = motor_params(root, names, task=task)
  for key in (*POLICY_KEYS, *keys):
    if key in meta:
      params[key] = np.array([float(v) for v in meta[key].split(",") if v.strip()])
    elif key in POLICY_KEYS:
      raise ValueError(f"Missing ONNX metadata {key}")
  print(f"ONNX step {meta.get('checkpoint_steps', 'unknown')}")

  def predict(obs):
    return session.run(None, {inputs[0].name: obs})[0].reshape(-1)

  return predict, names, params


def motor_torque(p, target, q, dq):
  """Nominal Unitree PD, bidirectional torque-speed envelope and friction."""
  pd = p["joint_stiffness"] * (target - q) - p["joint_damping"] * dq
  peak = np.minimum(np.where(pd * dq > 0, p["Y1"], p["Y2"]), p["effort_limit"])
  limit = peak * np.clip((p["X2"] - abs(dq)) / (p["X2"] - p["X1"]), 0, 1)
  friction = p["Fs"] * np.tanh(dq / p["Va"]) + p["Fd"] * dq
  return np.clip(
    np.clip(pd, -limit, limit) - friction, -p["effort_limit"], p["effort_limit"]
  )


def fallen_pose(root, rng):
  clips = sorted((root / "src/assets/motions/g1/amp/Recovery").glob("*.npz"))
  for i in rng.permutation(len(clips)):
    with np.load(clips[i]) as clip:
      quat = clip["body_quat_w"][:, 0]
      pos = clip["body_pos_w"][:, 0]
      ids = np.flatnonzero(
        (pos[:, 2] < 0.4) & (1 - 2 * (quat[:, 1:3] ** 2).sum(1) < 0.5)
      )
      if len(ids):
        k = rng.choice(ids)
        return pos[k, 2], quat[k], clip["joint_pos"][k]
  raise ValueError("No fallen poses found under AMP_mjlab/Recovery")


class AmpSim2Sim:
  go2 = False
  dof = 29
  default_height = 0.78
  min_height = 0.5

  def __init__(self, xml, policy, *, dt=0.005, decimation=4, delay=False, seed=42):
    self.predict, names, self.p = policy
    keys = GO2_MOTOR_KEYS if self.go2 else MOTOR_KEYS
    self.names = names
    self.xml = xml
    if len(set(names)) != self.dof or len(names) != self.dof:
      raise ValueError("Expected unique AMP joints")
    for key in (*POLICY_KEYS, *keys):
      x = self.p[key]
      if x.shape != (self.dof,) or not np.isfinite(x).all():
        raise ValueError(f"Invalid motor metadata {key}")
    if not self.go2 and (
      np.any(self.p["X2"] <= self.p["X1"]) or np.any(self.p["Va"] <= 0)
    ):
      raise ValueError("Invalid motor envelope or friction parameters")
    groups = self.p["group"]
    if not ((groups >= 0) & (groups < self.dof) & (groups == np.floor(groups))).all():
      raise ValueError("Invalid actuator group ids")
    if any(np.any(self.p[k] <= 0) for k in ("joint_stiffness", "effort_limit")):
      raise ValueError("Expected positive PD stiffness and effort limits")
    self.model = m = self.load_model(xml)
    m.opt.timestep = dt
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if m.nq != 7 + self.dof or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
      raise ValueError("Expected a floating-base AMP scene matching the policy")
    ids = [m.joint(name).id for name in names]
    self.qids, self.vids = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
    # Recreate the built-in position drives used by AMP. MuJoCo's implicit
    # solver needs the velocity derivative of PD, even with a custom envelope.
    drives = {
      int(jid): i
      for i, (jid, _) in enumerate(m.actuator_trnid)
      if m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT
    }
    if len(drives) != self.dof or m.nu != self.dof:
      raise ValueError("Expected one direct drive per joint")
    self.drives = np.array([drives[jid] for jid in ids])
    if not np.allclose(m.actuator_gear[:, 0], 1):
      raise ValueError("Expected unit transmission ratios")
    m.dof_armature[:6] = 0
    m.dof_armature[self.vids] = self.p["armature"]
    if not self.go2:
      m.dof_damping[:] = 0
    m.dof_frictionloss[:] = 0
    m.actuator_ctrllimited[:] = False
    m.actuator_forcelimited[:] = True
    m.actuator_forcerange[self.drives] = np.column_stack(
      (-self.p["effort_limit"], self.p["effort_limit"])
    )
    m.actuator_biastype[:] = mj.mjtBias.mjBIAS_AFFINE
    m.actuator_gainprm[self.drives, 0] = self.p["joint_stiffness"]
    m.actuator_biasprm[self.drives, 1] = -self.p["joint_stiffness"]
    m.actuator_biasprm[self.drives, 2] = -self.p["joint_damping"]
    mj.mj_setConst(m, mj.MjData(m))
    self.data = mj.MjData(m)
    self.decimation = decimation
    self.control_dt = dt * decimation
    self.rng = np.random.default_rng(seed)
    self.delay = delay
    self.groups = self.p["group"].astype(int)
    self.ngroups = int(self.groups.max()) + 1
    self.command = np.zeros(3, dtype=np.float32)
    self.action = np.zeros(self.dof, dtype=np.float32)
    self.history = np.empty((HISTORY, 9 + 3 * self.dof), dtype=np.float32)
    self.targets = np.empty((4, self.dof))
    self.reset()

  def load_model(self, xml):
    return mj.MjModel.from_xml_path(str(xml))

  def reset(self, height=None, recovery_root=None):
    if height is None:
      height = self.default_height
    d = self.data
    mj.mj_resetData(self.model, d)
    if recovery_root is not None:
      self.fall(recovery_root)
    else:
      d.qpos[:7] = [0.0, 0.0, height, 1.0, 0.0, 0.0, 0.0]
      d.qpos[self.qids] = self.p["default_joint_pos"]
      d.ctrl[self.drives] = self.p["default_joint_pos"]
      mj.mj_forward(self.model, d)
    self.action.fill(0)
    self.history[:] = self.frame()
    self.targets[:] = self.p["default_joint_pos"]
    self.first = True

  def fall(self, root):
    """Place the robot on the ground in situ, keeping time and controller history."""
    if self.go2:
      pose = fallen_poses(self.xml, self.names, self.rng, 1)[0]
      height, quat, q = pose[0], pose[1:5], pose[5:]
    else:
      height, quat, q = fallen_pose(root, self.rng)
    d = self.data
    d.qpos[2] = height
    d.qpos[3:7] = quat
    d.qpos[self.qids] = q
    d.qvel.fill(0)
    d.qacc_warmstart.fill(0)
    d.ctrl[self.drives] = q
    mj.mj_forward(self.model, d)

  @property
  def fallen(self):
    # AMP thresholds are for display only. Keep inferring even after prolonged falls.
    return self.data.qpos[2] < self.min_height or self.rotation()[2, 2] < np.cos(
      np.deg2rad(70)
    )

  def rotation(self):
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, self.data.qpos[3:7])
    return rot.reshape(3, 3)

  def frame(self):
    d = self.data
    return np.concatenate(
      (
        d.qvel[3:6],
        -self.rotation()[2],
        self.command,
        d.qpos[self.qids] - self.p["default_joint_pos"],
        d.qvel[self.vids],
        self.action,
      )
    ).astype(np.float32)

  def step(self):
    d = self.data
    self.history[:-1] = self.history[1:]
    self.history[-1] = self.frame()
    if self.first:
      self.history[:] = self.history[-1]
    action = self.predict(self.history.reshape(1, -1))
    if action.shape != (self.dof,) or not np.isfinite(action).all():
      raise ValueError("Expected one finite policy output per joint")
    self.action[:] = action
    target = self.p["default_joint_pos"] + self.p["action_scale"] * self.action
    if self.first:
      self.targets[:] = target
      self.first = False
    for _ in range(self.decimation):
      delayed = target
      if self.delay:
        self.targets[1:] = self.targets[:-1]
        self.targets[0] = target
        lag = self.rng.integers(4, size=self.ngroups)[self.groups]
        delayed = self.targets[lag, np.arange(self.dof)]
      if self.go2:
        d.ctrl[self.drives] = delayed
      else:
        q, dq = d.qpos[self.qids], d.qvel[self.vids]
        torque = motor_torque(self.p, delayed, q, dq)
        d.ctrl[self.drives] = (
          q + (torque + self.p["joint_damping"] * dq) / self.p["joint_stiffness"]
        )
      mj.mj_step(self.model, d)
    if not np.isfinite(d.qpos).all():
      raise FloatingPointError("Nonfinite MuJoCo state")


class G1Sim2Sim(AmpSim2Sim):
  """G1 with its Unitree torque-speed envelope."""


class Go2Sim2Sim(AmpSim2Sim):
  """Go2 uses native position drives, as in AMP_mjlab."""

  go2 = True
  dof = 12
  default_height = HEIGHT
  min_height = MIN_HEIGHT

  def load_model(self, xml):
    joint_order(self.names)
    spec = mj.MjSpec.from_file(str(xml))
    if not spec.actuators:
      for i, name in enumerate(self.names):
        drive = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT)
        drive.set_to_position(self.p["joint_stiffness"][i], self.p["joint_damping"][i])
    m = spec.compile()
    for i in range(m.ngeom):
      name = m.geom(i).name
      if name.endswith("_collision"):
        m.geom_contype[i], m.geom_conaffinity[i] = 1, 0
        m.geom_condim[i] = 1
      if name.endswith("_foot_collision"):
        m.geom_condim[i], m.geom_priority[i] = 3, 1
        m.geom_friction[i, 0] = 0.6
        m.geom_solimp[i, :3] = (0.9, 0.95, 0.023)
    return m
