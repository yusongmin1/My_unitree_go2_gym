"""Launch mjlab with the most recent Go2 MoB checkpoint or a selected local file."""
from argparse import ArgumentParser
from pathlib import Path

from mjlab.scripts.play import PlayConfig, run_play

from evaluate import latest
from go2_wtw import TASK

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--viewer", choices=["viser", "native"], default="viser")
    parser.add_argument("--device")
    args = parser.parse_args()
    checkpoint = args.checkpoint or latest()
    run_play(TASK, PlayConfig(checkpoint_file=str(checkpoint.resolve()),
                              viewer=args.viewer, device=args.device))
