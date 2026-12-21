"""Terrain-aware velocity command sampling for legged_gym.

Ported from ``go2_rl_lab/cmd_utils/rl_gym_cmd.py`` (Isaac Lab) and adapted to
Isaac Gym / legged_gym env buffers. Shared by Go2_DreamWaQ, Go2_AMP_DreamWaQ,
Go2_Cts, Go2_AMP_Cts, A2_DreamWaQ, and A2_Cts.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from isaacgym.torch_utils import quat_apply

from legged_gym.utils.math import wrap_to_pi

# Order matches ``Terrain.make_terrain`` category indices 0..5
DEFAULT_TERRAIN_NAMES: Tuple[str, ...] = (
    "smooth_slope",
    "rough_slope",
    "stairs_down",
    "stairs_up",
    "obstacles",
    "flat",
)

# [smooth, rough, stairs_down, stairs_up, obstacles, flat]
DEFAULT_TERRAIN_PROPORTIONS = [0.15, 0.15, 0.25, 0.30, 0.10, 0.05]

DEFAULT_TERRAIN_MAX_COMMAND_RANGES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "flat": {
        "lin_vel_x": (-2.5, 2.5),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-3.0, 3.0),
    },
    "smooth_slope": {
        "lin_vel_x": (-1.5, 1.5),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-1.5, 1.5),
    },
    "rough_slope": {
        "lin_vel_x": (-1.5, 1.5),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-1.5, 1.5),
    },
    "stairs_up": {
        "lin_vel_x": (-1.0, 1.0),  # raised by stairs_vel_curriculum
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-1.5, 1.5),
    },
    "stairs_down": {
        "lin_vel_x": (-1.0, 1.0),  # raised by stairs_vel_curriculum
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-1.5, 1.5),
    },
    "obstacles": {
        "lin_vel_x": (-1.0, 1.0),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-1.5, 1.5),
    },
    # 高台仅前向：vx≥0、vy=0；yaw 由 heading=0 闭环给出（见 highplatform cfg）
    "highplatform": {
        "lin_vel_x": (0.0, 1.0),
        "lin_vel_y": (0.0, 0.0),
        "ang_vel_yaw": (-1.5, 1.5),
    },
}

# Stairs max |vx| grows with training iterations.
# Aligns with legacy local schedule:
#   <=10000: 1.0; >10000: 1.2; >15000: 1.4; >25000: 1.5
DEFAULT_STAIRS_VEL_CURRICULUM = (
    {"iter": 0, "max": 1.0},
    {"iter": 10000, "max": 1.2},
    {"iter": 15000, "max": 1.4},
    {"iter": 25000, "max": 1.5},
)

# Direction codes: -1 → range lo, 0 → 0, +1 → range hi.
# Stage at 25000 drops diagonal (vx&vy both extreme), but keeps:
#   6× forward×yaw (vy=0) + 6× lateral×yaw (vx=0).
DEFAULT_LIMIT_VEL_CURRICULUM = (
    {
        "iter": 0,
        "lin_vel_x": [-1, 1],
        "lin_vel_y": [-1, 1],
        "ang_vel_yaw": [-1, 0, 1],
    },
    {
        "iter": 25000,
        "combos": (
            # 前进极速 × 转向（无横向）
            (-1, 0, -1),
            (-1, 0, 0),
            (-1, 0, 1),
            (1, 0, -1),
            (1, 0, 0),
            (1, 0, 1),
            # 横向极速 × 转向（无前进）——用户要的 6 种
            (0, -1, -1),
            (0, -1, 0),
            (0, -1, 1),
            (0, 1, -1),
            (0, 1, 0),
            (0, 1, 1),
        ),
    },
)

# Global command range curriculum (intersected with per-terrain caps).
DEFAULT_COMMAND_RANGE_CURRICULUM = (
    {
        "iter": 0,
        "lin_vel_x": (-1.0, 1.0),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-1.0, 1.0),
    },
    {
        "iter": 10000,
        "lin_vel_x": (-2.0, 2.0),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-2.0, 2.0),
    },
    {
        "iter": 20000,
        "lin_vel_x": (-2.5, 2.5),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-2.5, 2.5),
    },
    {
        "iter": 35000,
        "lin_vel_x": (-2.5, 2.5),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_yaw": (-3.0, 3.0),
    },
)

_COMMAND_NAMES = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
HEADING_TERRAINS = ("stairs_up", "stairs_down")


def cumulative_proportions(proportions: Sequence[float]) -> list:
    return [float(np.sum(proportions[: i + 1])) for i in range(len(proportions))]


def terrain_category_from_choice(
    choice: torch.Tensor,
    proportions_cum: Sequence[float],
) -> torch.Tensor:
    """Map column-normalized choice in [0, 1] to category index 0..N-1."""
    cat = torch.zeros(choice.shape[0], dtype=torch.long, device=choice.device)
    for i, p in enumerate(proportions_cum):
        cat = torch.where(choice >= p, torch.full_like(cat, i + 1), cat)
    return torch.clamp(cat, max=len(proportions_cum) - 1)


class TerrainPositionLookup:
    """Map world XY onto ``Terrain.terrain_type[row, col]`` category ids.

    Mesh is placed at ``(-border_size, -border_size)``, so cell ``(i, j)`` occupies
    world ``x ∈ [i·L, (i+1)·L)``, ``y ∈ [j·W, (j+1)·W)``. Positions outside the
    curriculum grid return ``-1``.
    """

    def __init__(self, terrain, device: str):
        self.env_length = float(terrain.env_length)
        self.env_width = float(terrain.env_width)
        self.num_rows = int(terrain.cfg.num_rows)
        self.num_cols = int(terrain.cfg.num_cols)
        self.grid = torch.as_tensor(terrain.terrain_type, device=device, dtype=torch.long)
        self.device = device

    def query(self, positions_xy: torch.Tensor) -> torch.Tensor:
        """Return category id per robot; ``-1`` if outside the generated grid."""
        rows = torch.floor(positions_xy[:, 0] / self.env_length).long()
        cols = torch.floor(positions_xy[:, 1] / self.env_width).long()
        inside = (
            (rows >= 0)
            & (rows < self.num_rows)
            & (cols >= 0)
            & (cols < self.num_cols)
            & torch.isfinite(positions_xy).all(dim=-1)
        )
        rows_c = rows.clamp(0, self.num_rows - 1)
        cols_c = cols.clamp(0, self.num_cols - 1)
        cats = self.grid[rows_c, cols_c]
        return torch.where(inside, cats, torch.full_like(cats, -1))


def log_terrain_level_stats(env, extras_episode: dict) -> None:
    """Write per-terrain curriculum means into ``extras['episode']``."""
    if not hasattr(env, "terrain_types") or not hasattr(env, "terrain"):
        return
    props = getattr(env.terrain, "proportions", None)
    if props is None:
        return
    _tt = env.terrain_types.float() / env.cfg.terrain.num_cols
    _tl = env.terrain_levels.float()
    names = getattr(env.cfg.terrain, "terrain_names", DEFAULT_TERRAIN_NAMES)
    n = min(len(props), len(names))
    lo = 0.0
    for i in range(n):
        hi = float(props[i])
        if i == n - 1:
            mask = _tt >= lo
        else:
            mask = (_tt >= lo) & (_tt < hi)
        key = f"terrain_level_{names[i]}"
        extras_episode[key] = torch.nan_to_num(_tl[mask].mean())
        lo = hi


class RLGymCommandManager:
    """Sample ``commands`` with per-terrain limits, stairs heading, and special modes."""

    def __init__(self, env):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        cfg_cmd = env.cfg.commands

        proportions = list(
            getattr(env.cfg.terrain, "terrain_proportions", DEFAULT_TERRAIN_PROPORTIONS)
        )
        self.terrain_names = tuple(
            getattr(env.cfg.terrain, "terrain_names", DEFAULT_TERRAIN_NAMES[: len(proportions)])
        )
        if len(self.terrain_names) < len(proportions):
            self.terrain_names = DEFAULT_TERRAIN_NAMES[: len(proportions)]
        self.proportions_cum = cumulative_proportions(proportions)

        self.heading_terrains = set(
            getattr(cfg_cmd, "heading_terrains", HEADING_TERRAINS)
        )
        self.heading_stiffness = float(getattr(cfg_cmd, "heading_control_stiffness", 0.5))
        self.min_norm = float(getattr(cfg_cmd, "min_norm", 0.2))
        self.stand_prob = float(getattr(cfg_cmd, "stand_prob", 0.05))
        self.spin_prob = float(getattr(cfg_cmd, "spin_prob", 0.05))
        self.limit_vel_prob = float(getattr(cfg_cmd, "limit_vel_prob", 0.15))
        self.num_steps_per_iter = int(
            getattr(getattr(env.cfg, "runner", object()), "num_steps_per_env", None)
            or getattr(cfg_cmd, "num_steps_per_iter", 24)
        )

        self.terrain_max_ranges = {
            **DEFAULT_TERRAIN_MAX_COMMAND_RANGES,
            **dict(getattr(cfg_cmd, "terrain_max_command_ranges", {}) or {}),
        }
        self.stairs_vel_curriculum = list(
            getattr(cfg_cmd, "stairs_vel_curriculum", DEFAULT_STAIRS_VEL_CURRICULUM)
        )
        self.command_range_curriculum = list(
            getattr(cfg_cmd, "command_range_curriculum", DEFAULT_COMMAND_RANGE_CURRICULUM)
        )
        self.command_range_curriculum.sort(key=lambda s: s["iter"])
        self.stairs_vel_curriculum.sort(key=lambda s: s["iter"])

        # Active global ranges (updated by curriculum)
        self.global_ranges = {
            "lin_vel_x": list(env.command_ranges["lin_vel_x"])
            if not torch.is_tensor(env.command_ranges["lin_vel_x"])
            else list(cfg_cmd.ranges.lin_vel_x),
            "lin_vel_y": list(env.command_ranges["lin_vel_y"])
            if not torch.is_tensor(env.command_ranges["lin_vel_y"])
            else list(cfg_cmd.ranges.lin_vel_y),
            "ang_vel_yaw": list(env.command_ranges["ang_vel_yaw"]),
            "heading": list(env.command_ranges.get("heading", [-3.14, 3.14])),
        }

        # Per-env sampling bounds [num_envs, 3, 2] for vx, vy, yaw
        self.env_ranges = torch.zeros(self.num_envs, 3, 2, device=self.device)
        self.heading_enabled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.last_is_limit_vel = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Reuse env stand/spin flags when present (AMP_DreamWaQ rewards)
        if hasattr(env, "is_stand_env") and isinstance(env.is_stand_env, torch.Tensor):
            self.is_stand_env = env.is_stand_env
        else:
            self.is_stand_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            env.is_stand_env = self.is_stand_env
        if hasattr(env, "is_spin_env") and isinstance(env.is_spin_env, torch.Tensor):
            self.is_spin_env = env.is_spin_env
        else:
            self.is_spin_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            env.is_spin_env = self.is_spin_env

        # Limit-velocity curriculum (direction codes → rebuilt when stages unlock)
        self.limit_vel_curriculum = list(
            getattr(cfg_cmd, "limit_vel_curriculum", DEFAULT_LIMIT_VEL_CURRICULUM)
        )
        self.limit_vel_curriculum.sort(key=lambda s: s["iter"])
        self.limit_vel: Dict[str, list] = {}
        self.limit_vel_comb = torch.zeros(0, 3, dtype=torch.long, device=self.device)
        self._update_limit_vel_curriculum(force=True)

        # Position → category lookup (falls back to assigned columns if no trimesh grid)
        self._terrain_lookup = None
        terrain = getattr(env, "terrain", None)
        if (
            terrain is not None
            and getattr(getattr(env.cfg, "terrain", None), "mesh_type", None)
            in ("trimesh", "heightfield")
            and hasattr(terrain, "terrain_type")
        ):
            self._terrain_lookup = TerrainPositionLookup(terrain, self.device)
        self.current_terrain_ids = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._flat_category = (
            self.terrain_names.index("flat") if "flat" in self.terrain_names else 0
        )
        self._highplatform_category = (
            self.terrain_names.index("highplatform")
            if "highplatform" in self.terrain_names
            else -1
        )
        self.highplatform_cfg = getattr(cfg_cmd, "highplatform", None)
        # Peak distance from env origin this episode (Isaac Lab style terrain curriculum)
        self.max_move_distance = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )

        self._refresh_env_ranges()

    # ------------------------------------------------------------------ helpers
    def _current_iter(self) -> int:
        return int(self.env.common_step_counter // max(self.num_steps_per_iter, 1))

    def _root_xy(self) -> torch.Tensor:
        return self.env.root_states[:, :2]

    def _terrain_categories(self, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Category from robot world XY (true position lookup)."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        if self._terrain_lookup is not None:
            cats = self._terrain_lookup.query(self._root_xy()[env_ids])
            # Outside the curriculum grid → treat as flat
            cats = torch.where(
                cats < 0,
                torch.full_like(cats, self._flat_category),
                cats,
            )
            # Clamp unknown idx (parkour cells etc.) into known name range
            cats = torch.clamp(cats, 0, len(self.terrain_names) - 1)
            return cats

        # Plane / no grid: fall back to assigned curriculum columns
        if not hasattr(self.env, "terrain_types"):
            return torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
        types = self.env.terrain_types[env_ids]
        choice = types.float() / float(self.env.cfg.terrain.num_cols) + 1.0e-3
        return terrain_category_from_choice(choice, self.proportions_cum)

    def _build_limit_vel_comb(self, stage: dict) -> torch.Tensor:
        """Build direction-code rows from axis lists or an explicit ``combos`` table."""
        if "combos" in stage:
            return torch.tensor(stage["combos"], device=self.device, dtype=torch.long)
        return torch.tensor(
            list(
                product(
                    stage["lin_vel_x"],
                    stage["lin_vel_y"],
                    stage["ang_vel_yaw"],
                )
            ),
            device=self.device,
            dtype=torch.long,
        )

    def _update_limit_vel_curriculum(self, force: bool = False) -> None:
        """Activate the latest reached limit-vel stage (full replace, like Isaac Lab)."""
        if not self.limit_vel_curriculum and not force:
            return
        it = self._current_iter()
        active = None
        for stage in self.limit_vel_curriculum:
            if it >= stage["iter"]:
                active = stage
        if active is None:
            return
        if "combos" in active:
            self.limit_vel = {"combos": list(active["combos"])}
        else:
            self.limit_vel = {
                "lin_vel_x": list(active["lin_vel_x"]),
                "lin_vel_y": list(active["lin_vel_y"]),
                "ang_vel_yaw": list(active["ang_vel_yaw"]),
            }
        self.limit_vel_comb = self._build_limit_vel_comb(active)

    def _update_curricula(self) -> None:
        it = self._current_iter()
        for stage in self.command_range_curriculum:
            if it >= stage["iter"]:
                self.global_ranges["lin_vel_x"] = list(stage["lin_vel_x"])
                self.global_ranges["lin_vel_y"] = list(stage["lin_vel_y"])
                self.global_ranges["ang_vel_yaw"] = list(stage["ang_vel_yaw"])

        stairs_max = self.stairs_vel_curriculum[0]["max"]
        for stage in self.stairs_vel_curriculum:
            if it >= stage["iter"]:
                stairs_max = stage["max"]
        for name in ("stairs_up", "stairs_down"):
            if name in self.terrain_max_ranges:
                self.terrain_max_ranges[name]["lin_vel_x"] = (-stairs_max, stairs_max)

        self._update_limit_vel_curriculum()

        # Keep env.command_ranges (scalar lists) in sync for logging / heading clip
        cr = self.env.command_ranges
        if not torch.is_tensor(cr["lin_vel_x"]):
            cr["lin_vel_x"] = list(self.global_ranges["lin_vel_x"])
            cr["lin_vel_y"] = list(self.global_ranges["lin_vel_y"])
            cr["ang_vel_yaw"] = list(self.global_ranges["ang_vel_yaw"])

    def _refresh_env_ranges(self) -> None:
        """Recompute per-env limits / heading flags from current robot positions."""
        self._update_curricula()
        cats = self._terrain_categories()
        self.current_terrain_ids[:] = cats
        g = self.global_ranges
        self.heading_enabled[:] = False
        for i, name in enumerate(self.terrain_names):
            mask = cats == i
            if not mask.any():
                continue
            limits = self.terrain_max_ranges.get(name, {})
            for axis, key in enumerate(_COMMAND_NAMES):
                lo, hi = g[key]
                tlo, thi = limits.get(key, (-float("inf"), float("inf")))
                self.env_ranges[mask, axis, 0] = max(lo, tlo)
                self.env_ranges[mask, axis, 1] = min(hi, thi)
            self.heading_enabled[mask] = name in self.heading_terrains

    def _clip_commands_to_env_ranges(self, env_ids: Optional[torch.Tensor] = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        cmds = self.env.commands
        limits = self.env_ranges[env_ids]
        cmds[env_ids, 0] = torch.clamp(cmds[env_ids, 0], limits[..., 0, 0], limits[..., 0, 1])
        cmds[env_ids, 1] = torch.clamp(cmds[env_ids, 1], limits[..., 1, 0], limits[..., 1, 1])
        cmds[env_ids, 2] = torch.clamp(cmds[env_ids, 2], limits[..., 2, 0], limits[..., 2, 1])

    def _sample_heading_targets(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        h_lo, h_hi = self.global_ranges["heading"]
        self.env.commands[env_ids, 3] = self._sample_uniform(
            torch.full((len(env_ids),), h_lo, device=self.device),
            torch.full((len(env_ids),), h_hi, device=self.device),
        )
        # 高台固定 heading=0（正对坑壁 / 仅前向）
        if self._highplatform_category >= 0 and self.highplatform_cfg is not None:
            hp_mask = self.current_terrain_ids[env_ids] == self._highplatform_category
            if hp_mask.any():
                hp = self.highplatform_cfg
                hh = list(getattr(hp, "heading", [0.0, 0.0]))
                self.env.commands[env_ids[hp_mask], 3] = self._sample_uniform(
                    torch.full((int(hp_mask.sum()),), float(hh[0]), device=self.device),
                    torch.full((int(hp_mask.sum()),), float(hh[1]), device=self.device),
                )

    def _apply_highplatform_forward_only(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Force highplatform envs to forward-only cmds; return mask over ``env_ids``."""
        if (
            len(env_ids) == 0
            or self._highplatform_category < 0
            or self.highplatform_cfg is None
        ):
            return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)

        hp_mask = self.current_terrain_ids[env_ids] == self._highplatform_category
        hp_ids = env_ids[hp_mask]
        if len(hp_ids) == 0:
            return hp_mask

        hp = self.highplatform_cfg
        vx = list(getattr(hp, "lin_vel_x_pos", [0.0, 1.0]))
        vy = list(getattr(hp, "lin_vel_y", [0.0, 0.0]))
        hh = list(getattr(hp, "heading", [0.0, 0.0]))
        n = len(hp_ids)
        cmds = self.env.commands
        cmds[hp_ids, 0] = self._sample_uniform(
            torch.full((n,), float(vx[0]), device=self.device),
            torch.full((n,), float(vx[1]), device=self.device),
        )
        cmds[hp_ids, 1] = self._sample_uniform(
            torch.full((n,), float(vy[0]), device=self.device),
            torch.full((n,), float(vy[1]), device=self.device),
        )
        cmds[hp_ids, 2] = 0.0
        cmds[hp_ids, 3] = self._sample_uniform(
            torch.full((n,), float(hh[0]), device=self.device),
            torch.full((n,), float(hh[1]), device=self.device),
        )
        # tiny vx → 0（与 min_norm 一致，避免原地蹭）
        tiny = cmds[hp_ids, 0].abs() < self.min_norm
        if tiny.any():
            # 高台不允许倒退/侧移；过小则抬到 min_norm 正向前
            cmds[hp_ids[tiny], 0] = self.min_norm
        self.heading_enabled[hp_ids] = True
        self.is_stand_env[hp_ids] = False
        self.is_spin_env[hp_ids] = False
        self.last_is_limit_vel[hp_ids] = False
        return hp_mask

    def _sample_uniform(self, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        return lo + torch.rand(lo.shape[0], device=self.device) * (hi - lo)

    def _apply_limit_commands(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0 or self.limit_vel_comb.numel() == 0:
            return
        idx = torch.randint(
            0, self.limit_vel_comb.shape[0], (len(env_ids),), device=self.device
        )
        comb = self.limit_vel_comb[idx]
        cmds = self.env.commands
        for axis, key in enumerate(_COMMAND_NAMES):
            direction = comb[:, axis]
            lo = self.env_ranges[env_ids, axis, 0]
            hi = self.env_ranges[env_ids, axis, 1]
            value = torch.where(direction < 0, lo, torch.where(direction > 0, hi, torch.zeros_like(lo)))
            cmds[env_ids, axis] = value

    # ------------------------------------------------------------------- public
    def resample(self, env_ids: torch.Tensor) -> None:
        """Resample velocity / heading commands for ``env_ids``."""
        if len(env_ids) == 0:
            return
        self._refresh_env_ranges()

        env = self.env
        cmds = env.commands
        self.is_stand_env[env_ids] = False
        self.is_spin_env[env_ids] = False

        ranges = self.env_ranges[env_ids]
        cmds[env_ids, 0] = self._sample_uniform(ranges[:, 0, 0], ranges[:, 0, 1])
        cmds[env_ids, 1] = self._sample_uniform(ranges[:, 1, 0], ranges[:, 1, 1])

        heading_mask = self.heading_enabled[env_ids]
        heading_ids = env_ids[heading_mask]
        non_heading_ids = env_ids[~heading_mask]

        if len(heading_ids) > 0:
            self._sample_heading_targets(heading_ids)
            # yaw filled every step by update_step / apply_heading
            cmds[heading_ids, 2] = 0.0

        if len(non_heading_ids) > 0:
            nr = self.env_ranges[non_heading_ids]
            cmds[non_heading_ids, 2] = self._sample_uniform(nr[:, 2, 0], nr[:, 2, 1])
            cmds[non_heading_ids, 3] = 0.0

        # Drop tiny linear commands
        lin_norm = torch.norm(cmds[env_ids, :2], dim=1)
        cmds[env_ids, :2] *= (lin_norm > self.min_norm).unsqueeze(1)

        # Extreme / limit-velocity modes (skip heading terrains so stairs stay forward-ish)
        # 高台禁止 limit/stand/spin，必须仅前向
        hp_env_mask = (
            (self.current_terrain_ids[env_ids] == self._highplatform_category)
            if self._highplatform_category >= 0
            else torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        )
        special_block = heading_mask | hp_env_mask
        rand = torch.rand(len(env_ids), device=self.device)
        cursor = 0.0
        if self.limit_vel_prob > 0.0:
            limit_mask = (rand >= cursor) & (rand < cursor + self.limit_vel_prob) & ~special_block
            limit_ids = env_ids[limit_mask]
            if len(limit_ids) > 0:
                if getattr(self.env.cfg.commands, "limit_vel_invert_when_continuous", True):
                    was = self.last_is_limit_vel[limit_ids]
                    invert_ids = limit_ids[was]
                    cmds[invert_ids, :3] *= -1.0
                    change_ids = limit_ids[~was]
                else:
                    change_ids = limit_ids
                self._apply_limit_commands(change_ids)
                self.last_is_limit_vel[env_ids] = False
                self.last_is_limit_vel[limit_ids] = True
            else:
                self.last_is_limit_vel[env_ids] = False
            cursor += self.limit_vel_prob
        else:
            self.last_is_limit_vel[env_ids] = False

        # Stand still
        if self.stand_prob > 0.0:
            stand_mask = (rand >= cursor) & (rand < cursor + self.stand_prob) & ~special_block
            stand_ids = env_ids[stand_mask]
            if len(stand_ids) > 0:
                cmds[stand_ids] = 0.0
                self.is_stand_env[stand_ids] = True
            cursor += self.stand_prob

        # Spin in place
        if self.spin_prob > 0.0:
            spin_mask = (rand >= cursor) & (rand < cursor + self.spin_prob) & ~special_block
            spin_ids = env_ids[spin_mask]
            if len(spin_ids) > 0:
                cmds[spin_ids, :2] = 0.0
                yaw = self._sample_uniform(
                    self.env_ranges[spin_ids, 2, 0],
                    self.env_ranges[spin_ids, 2, 1],
                )
                tiny = yaw.abs() < 0.1
                cmds[spin_ids, 2] = yaw
                cmds[spin_ids, 3] = 0.0
                if tiny.any():
                    tiny_ids = spin_ids[tiny]
                    cmds[tiny_ids] = 0.0
                    self.is_stand_env[tiny_ids] = True
                    spin_ids = spin_ids[~tiny]
                if len(spin_ids) > 0:
                    self.is_spin_env[spin_ids] = True

        # 高台覆盖：仅前向（vx∈[0,1], vy=0, heading=0），最后执行保证不被上面改乱
        self._apply_highplatform_forward_only(env_ids)

        # Final hard clip to current terrain limits
        ranges = self.env_ranges[env_ids]
        cmds[env_ids, 0] = torch.clamp(
            cmds[env_ids, 0], ranges[:, 0, 0], ranges[:, 0, 1]
        )
        cmds[env_ids, 1] = torch.clamp(
            cmds[env_ids, 1], ranges[:, 1, 0], ranges[:, 1, 1]
        )
        cmds[env_ids, 2] = torch.clamp(
            cmds[env_ids, 2], ranges[:, 2, 0], ranges[:, 2, 1]
        )

    def apply_heading(self) -> None:
        """Overwrite yaw with heading-error feedback on heading terrains only."""
        env = self.env
        if not getattr(env.cfg.commands, "heading_command", True):
            return
        mask = self.heading_enabled.clone()
        # Stand / spin keep direct yaw
        mask &= ~self.is_stand_env
        mask &= ~self.is_spin_env
        if not mask.any():
            return

        forward = quat_apply(env.base_quat, env.forward_vec)
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        yaw_cmd = self.heading_stiffness * wrap_to_pi(env.commands[:, 3] - heading)
        lo = self.env_ranges[:, 2, 0]
        hi = self.env_ranges[:, 2, 1]
        yaw_cmd = torch.clamp(yaw_cmd, lo, hi)
        env.commands[:, 2] = torch.where(mask, yaw_cmd, env.commands[:, 2])

    def update_step(self) -> None:
        """Per-control-step: re-query position, clip speeds, toggle heading on/off."""
        # Track farthest walk from spawn (used by terrain curriculum on reset)
        if hasattr(self.env, "env_origins"):
            dist = torch.norm(self._root_xy() - self.env.env_origins[:, :2], dim=1)
            self.max_move_distance = torch.maximum(self.max_move_distance, dist)

        prev_heading = self.heading_enabled.clone()
        self._refresh_env_ranges()

        # Entered stairs (or other heading terrain): sample a fresh heading target
        newly_heading = self.heading_enabled & ~prev_heading & ~self.is_stand_env & ~self.is_spin_env
        if newly_heading.any():
            self._sample_heading_targets(newly_heading.nonzero(as_tuple=False).flatten())

        # Left heading terrain: keep last yaw command (already in commands[:, 2])
        left_heading = prev_heading & ~self.heading_enabled
        if left_heading.any():
            self.env.commands[left_heading, 3] = 0.0

        # 刚进入高台：采样一次仅前向命令；已在高台上则只靠 ranges 夹紧 (vx≥0, vy=0)
        if self._highplatform_category >= 0 and self.highplatform_cfg is not None:
            on_hp = self.current_terrain_ids == self._highplatform_category
            newly_hp = newly_heading & on_hp
            if newly_hp.any():
                self._apply_highplatform_forward_only(
                    newly_hp.nonzero(as_tuple=False).flatten()
                )
            # 持续在高台：禁止侧移 / 倒退残留，heading 钉在 0
            if on_hp.any():
                cmds = self.env.commands
                cmds[on_hp, 1] = 0.0
                cmds[on_hp, 0] = torch.clamp(cmds[on_hp, 0], min=0.0)
                cmds[on_hp, 3] = 0.0
                self.heading_enabled[on_hp] = True
                self.is_stand_env[on_hp] = False
                self.is_spin_env[on_hp] = False

        self._clip_commands_to_env_ranges()
        self.apply_heading()

    def episode_max_distance(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Peak distance from env origin during the episode (for terrain level-up)."""
        return self.max_move_distance[env_ids]

    def reset_max_move_distance(self, env_ids: torch.Tensor) -> None:
        """Clear peak-distance buffer after terrain curriculum consumes it."""
        self.max_move_distance[env_ids] = 0.0

    def max_command_x(self) -> float:
        return float(self.global_ranges["lin_vel_x"][1])

    def max_command_yaw(self) -> float:
        return float(self.global_ranges["ang_vel_yaw"][1])


def attach_command_manager(env) -> RLGymCommandManager:
    """Create and attach a manager on ``env`` (idempotent)."""
    if getattr(env, "rl_gym_cmd", None) is None:
        env.rl_gym_cmd = RLGymCommandManager(env)
    return env.rl_gym_cmd


__all__ = [
    "RLGymCommandManager",
    "TerrainPositionLookup",
    "attach_command_manager",
    "log_terrain_level_stats",
    "DEFAULT_TERRAIN_NAMES",
    "DEFAULT_TERRAIN_PROPORTIONS",
    "DEFAULT_TERRAIN_MAX_COMMAND_RANGES",
    "DEFAULT_LIMIT_VEL_CURRICULUM",
    "HEADING_TERRAINS",
]
