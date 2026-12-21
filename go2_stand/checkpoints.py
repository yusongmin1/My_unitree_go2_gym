"""Resolve only checkpoints trained with the current actor observation contract."""
from pathlib import Path
import torch
from . import ACTOR_DIM, EXPERIMENT

RUNS = Path(__file__).resolve().parents[1] / "logs" / "rsl_rl" / EXPERIMENT


def resolve_checkpoint(path=None):
    if path is None:
        files = sorted(RUNS.glob("*/model_*.pt"),
                       key=lambda p: (p.parent.name, int(p.stem.split("_")[-1])),
                       reverse=True)
        if not files:
            raise FileNotFoundError(f"No {ACTOR_DIM}-input checkpoint under {RUNS}. Run ./train.sh first.")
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
        dim = state["mlp.0.weight"].shape[1]
        if dim != ACTOR_DIM:
            raise ValueError(f"{candidate} expects {dim} inputs, current Actor uses {ACTOR_DIM}. "
                             f"Choose a model from {EXPERIMENT}.")
        return candidate, state
