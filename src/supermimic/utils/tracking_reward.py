"""Tracking reward of the env's ``cfg.rewards`` on world-frame bodies.

Each term scores the error of the same name: ``weight * exp(-err / std**2)`` for a
term with a ``std`` param, ``weight * err`` otherwise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul

if TYPE_CHECKING:
  from mjlab.managers import RewardTermCfg

Bodies = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  aux_state: torch.Tensor,
) -> Bodies:
  """Re-anchor target bodies to the predicted root xy + yaw in ``aux_state``.

  The frame keeps the target root's z and roll/pitch; velocities only rotate. This
  matches ``MotionCommand.update_relative_body_poses`` and ``to_robot_heading``.
  """
  delta_pos = torch.cat([aux_state[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

  tgt_pos = delta_pos.unsqueeze(-2) + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


def tracking_reward(
  reward_terms: dict[str, RewardTermCfg],
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  aux_state: torch.Tensor,
  pred_bodies: Bodies,
  target_bodies: Bodies,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
) -> torch.Tensor:
  """``dt`` times the weighted sum of ``reward_terms``.

  ``pred_bodies`` are the predicted world-frame ``(pos, rot_mat, lin_vel, ang_vel)``
  and ``target_bodies`` the reference ``(pos, quat, lin_vel, ang_vel)``, root first.
  """
  pos, rot_mat, lin_vel, ang_vel = pred_bodies
  target_pos, target_quat = target_bodies[:2]
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    *target_bodies, aux_state
  )
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  errors = {
    "motion_global_root_pos": torch.sum(
      (pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1
    ),
    "motion_global_root_ori": rotation_error_magnitude(
      rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
    )
    ** 2,
    "motion_body_pos": torch.sum((pos - tgt_pos) ** 2, dim=-1).mean(-1),
    "motion_body_ori": (rotation_error_magnitude(rot_mat, tgt_mat) ** 2).mean(-1),
    "motion_body_lin_vel": torch.sum((lin_vel - tgt_lin_vel) ** 2, dim=-1).mean(-1),
    "motion_body_ang_vel": torch.sum((ang_vel - tgt_ang_vel) ** 2, dim=-1).mean(-1),
    "action_rate_l2": torch.sum((action - last_action) ** 2, dim=-1),
    "joint_limit": torch.sum(
      (lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0), dim=-1
    ),
  }
  return dt * sum(
    term.weight * torch.exp(-errors[name] / term.params["std"] ** 2)
    if "std" in term.params
    else term.weight * errors[name]
    for name, term in reward_terms.items()
  )
