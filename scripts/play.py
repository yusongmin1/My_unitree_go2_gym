"""Play the latest saved stand policy, opening the native viewer when available."""
import argparse
import os
from pathlib import Path

from mjlab.scripts.play import PlayConfig, run_play
from go2_stand import HIM_TASK, NOREF_HIM_TASK, NOREF_TASK, TASK
from go2_stand.checkpoints import resolve_checkpoint
from export import export_onnx, load_actor


def has_display():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def select_viewer(requested="auto"):
    if requested != "auto":
        return requested
    return "native" if has_display() else "viser"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        help="Checkpoint path. Default: latest training checkpoint")
    parser.add_argument("--him", action="store_true",
                        help="HIM task: ONNX input is the flat 6-frame history (306)")
    parser.add_argument("--noref", action="store_true",
                        help="Task without reference motion: actions are offsets from the default pose")
    parser.add_argument("--viewer", choices=("auto", "native", "viser"), default="auto",
                        help="Viewer backend. Default: native with a display, otherwise viser")
    parser.add_argument("--onnx-output", type=Path,
                        help="ONNX output path. Default: <checkpoint dir>/export/policy.onnx")
    args = parser.parse_args()
    checkpoint, state = resolve_checkpoint(args.checkpoint, him=args.him, noref=args.noref)
    viewer = select_viewer(args.viewer)
    onnx_output = args.onnx_output or checkpoint.parent / "export" / "policy.onnx"
    if args.him:
        from go2_stand.him import export_onnx as export_him
        export_him(state, onnx_output)
    else:
        actor, _ = load_actor(checkpoint)
        export_onnx(actor, onnx_output)
    print(f"Exported ONNX {checkpoint} -> {onnx_output}")
    task = ((NOREF_HIM_TASK if args.him else NOREF_TASK) if args.noref
            else (HIM_TASK if args.him else TASK))
    run_play(task,
             PlayConfig(viewer=viewer, num_envs=1, checkpoint_file=str(checkpoint)))


if __name__ == "__main__":
    main()
