"""Export an actor checkpoint to TorchScript and/or ONNX for deployment."""
import argparse
from pathlib import Path

import torch

from go2_stand import ACTOR_DIM
from go2_stand.checkpoints import resolve_checkpoint


class Actor(torch.nn.Module):
    def __init__(self, network, mean, std):
        super().__init__()
        self.network = network
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, obs):
        return self.network((obs - self.mean) / (self.std + .01))


def load_actor(path=None):
    candidate, state = resolve_checkpoint(path)
    layers = []
    width = ACTOR_DIM
    for i in (0, 2, 4, 6):
        weight = state[f"mlp.{i}.weight"]
        layer = torch.nn.Linear(width, weight.shape[0])
        layer.load_state_dict({"weight": weight, "bias": state[f"mlp.{i}.bias"]})
        layers.append(layer)
        width = layer.out_features
        if i != 6:
            layers.append(torch.nn.ELU())
    if width != 12:
        raise ValueError(f"Expected 12 actions, got {width}")
    network = torch.nn.Sequential(*layers).eval()
    mean = state["obs_normalizer._mean"].reshape(1, -1).float()
    std = state["obs_normalizer._std"].reshape(1, -1).float()
    return Actor(network, mean, std).eval(), candidate


def export_onnx(actor, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, ACTOR_DIM)
    torch.onnx.export(
        actor, (example,), str(output),
        input_names=["obs"], output_names=["actions"], opset_version=17,
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        dynamo=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        help="Checkpoint path. Default: latest training checkpoint")
    parser.add_argument("--output", type=Path,
                        help="TorchScript output path. Default: <checkpoint dir>/export/policy.pt")
    parser.add_argument("--onnx-output", type=Path,
                        help="ONNX output path. Default: <output dir>/policy.onnx")
    parser.add_argument("--format", choices=("torchscript", "onnx", "both"), default="both",
                        help="Export format. Default: both")
    args = parser.parse_args()
    actor, candidate = load_actor(args.checkpoint)
    output = args.output or candidate.parent / "export" / "policy.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, ACTOR_DIM)
    if args.format in ("torchscript", "both"):
        traced = torch.jit.trace(actor, example)
        torch.testing.assert_close(traced(example), actor(example))
        traced.save(str(output))
        print(f"Exported TorchScript {candidate} -> {output}")
    if args.format in ("onnx", "both"):
        onnx_output = args.onnx_output or output.parent / "policy.onnx"
        export_onnx(actor, onnx_output)
        print(f"Exported ONNX {candidate} -> {onnx_output}")


if __name__ == "__main__":
    main()
