"""Resolve only checkpoints trained with the current actor observation contract."""
from pathlib import Path
import torch
from . import ACTOR_DIM, EXPERIMENT, HIM_EXPERIMENT

LOGS = Path(__file__).resolve().parents[1] / "logs" / "rsl_rl"
RUNS = LOGS / EXPERIMENT


def resolve_checkpoint(path=None, him=False):
    runs = LOGS / HIM_EXPERIMENT if him else RUNS
    if path is None:
        files = sorted(runs.glob("*/model_*.pt"),
                       key=lambda p: (p.parent.name, int(p.stem.split("_")[-1])),
                       reverse=True)
        if not files:
            raise FileNotFoundError(f"No checkpoint under {runs}. Run scripts/train.sh{' --him' if him else ''} first.")
    else:
        files = [Path(path)]
    for candidate in files:
        try:
            state = torch.load(candidate, map_location="cpu", weights_only=True)["actor_state_dict"]
        except (OSError, RuntimeError, EOFError) as exc:
            if candidate == files[-1]:
                raise
            print(f"Skipping unreadable checkpoint {candidate}: {exc}")
            continue
        is_him = "estimator.encoder.0.weight" in state
        if is_him != him:
            raise ValueError(f"{candidate} is {'a HIM' if is_him else 'a plain'} checkpoint. "
                             f"{'Add' if is_him else 'Drop'} --him.")
        dim = state["obs_normalizer._mean"].shape[-1] if him else state["mlp.0.weight"].shape[1]
        if dim != ACTOR_DIM:
            raise ValueError(f"{candidate} expects {dim} inputs, current Actor uses {ACTOR_DIM}. "
                             f"Choose a model from {runs.name}.")
        return candidate, state
