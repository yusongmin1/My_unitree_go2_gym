"""Open a local mjlab Viser viewer, using the latest saved policy by default."""
import argparse
from mjlab.scripts.play import PlayConfig, run_play
from go2_stand import TASK
from go2_stand.checkpoints import resolve_checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    run_play(TASK, PlayConfig(viewer="viser", num_envs=1,
                              checkpoint_file=str(resolve_checkpoint(args.checkpoint)[0])))
