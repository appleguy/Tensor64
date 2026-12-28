"""Stream just the 507 midpoint inference state from the native rolling save.

Run on the training host. --audit compares the active checkpoint structure to
the parent export in memory. --emit writes a PyTorch stream to stdout only.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path("/srv/wNVM/t64/engram-memrun-20261224/rows/mem/run")
ROLLING = Path("/srv/qwen-optane/t64-ckpt/007b2d0928/54dcf44fc6f0-train262144")
MIDPOINT = 245760
RUN = "54dcf44fc6f0b511afb75ba2d7fa47adb7b6014d09821f07a2055da8855b7236"
PARENT = "5473d6aaea029acf0c069ee66dab4835c5932b793ada8a4bc8d47a86b4729b03"


def weights(tensors):
    """Lightning prepends model. to parameters and buffers, including PKM BN."""
    result = {}
    for name, value in tensors.items():
        if not name.startswith("model.") or not isinstance(value, torch.Tensor):
            raise ValueError("Expected a model state dictionary")
        # torch.save serializes whole storages even for small tensor views.
        if value.untyped_storage().nbytes() != value.numel() * value.element_size():
            raise ValueError("Unexpected shared tensor storage")
        result[name.removeprefix("model.")] = value
    return result


def inference_state(ckpt, marker, identity):
    """Allowlist the model, inference settings and checkpoint identifiers."""
    stage = marker["stage"]
    trainer = ckpt["n1"]
    progress = marker["progress"]
    if (stage["run"] != RUN or stage["parent"] != PARENT or identity["run_id"] != RUN
            or (stage["start"], stage["stop"]) != (229376, 262144)
            or trainer["recovery_stage"] != stage or trainer["progress"] != progress
            or trainer["recovery_parent"]["checkpoint_sha256"] != PARENT
            or json.loads(json.dumps(trainer["identity"])) != identity
            or progress[0] != progress[1] * 64):
        raise ValueError("Wrong 507 recovery identity")
    model = weights(ckpt["state_dict"])
    if (model["pkm.values"].shape != (262144, 510)
            or any(model["pkm." + kind].shape != (3, 512) for kind in ("norm_mean", "norm_var"))
            or ckpt["env"].get("T64_PKM") != "512"):
        raise ValueError("Wrong PKM bank or trained normalization statistics")
    keys = ("run_id", "graph_sha", "binding_sha", "data_sha")
    return dict(model=model, progress=progress, recovery_sha256=marker["sha256"],
                env={k: v for k, v in ckpt["env"].items() if k.startswith("T64_")},
                **{k: identity[k] for k in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--emit", metavar="CHECKPOINT_SHA256")
    args = parser.parse_args()
    marker = json.loads((ROLLING / "active.json").read_bytes())
    step = marker["progress"][1]
    if args.emit is not None and (step != MIDPOINT or args.emit != marker["sha256"]):
        raise ValueError("Expected the step 245760 checkpoint and its published digest")
    identity = json.loads((ROOT / "train262144/identity.json").read_bytes())["identity"]
    path = ROLLING / f"step-{step:08d}.ckpt"
    # The trainer unlinks the previous rolling save after publishing the next
    # marker. Hold this inode across both verification and the read-only mmap.
    try:
        source = path.open("rb")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Step {step} has rotated out of recovery") from exc
    with source:
        if subprocess.check_output(["zhash", "-"], stdin=source).decode().split()[0] != marker["sha256"]:
            raise ValueError("Recovery hash differs from marker")
        ckpt = torch.load(f"/proc/self/fd/{source.fileno()}", map_location="cpu",
                          mmap=True, weights_only=True)
        state = inference_state(ckpt, marker, identity)
        del ckpt
    if args.audit:
        parent = torch.load(ROOT / "train229376/export/model.pt", map_location="cpu",
                            mmap=True, weights_only=True)
        baseline = parent["model"]
        model = state["model"]
        if (state["env"] != parent["env"] or set(model) != set(baseline)
                or any(v.shape != baseline[k].shape or v.dtype != baseline[k].dtype
                       for k, v in model.items())):
            raise ValueError("Recovery state is incompatible with the parent")
        print(json.dumps(dict(step=step, tensors=len(model), checkpoint=marker["sha256"],
                              bytes=sum(v.numel()*v.element_size() for v in model.values()))))
    else:
        torch.save(state, sys.stdout.buffer)


if __name__ == "__main__":
    main()
