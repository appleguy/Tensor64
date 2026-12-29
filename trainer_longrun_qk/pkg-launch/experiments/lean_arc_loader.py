"""Load one frozen Flux model for the independent ARC validation evaluator."""

import json
from functools import cache
from pathlib import Path
from subprocess import check_output
from types import ModuleType, SimpleNamespace

import torch


FLUX = Path("/mnt/d/t64")
ORIGINAL = FLUX / "haidass-16384-20261228"
GROUPED = FLUX / "h12kv4-lean-16384-20261228"
CHECKPOINTS = {
    1135: ("off", ORIGINAL / "off.pt", None, None),
    1181: ("h12kv4", GROUPED / "h12kv4.pt", None, None),
    1204: ("h12kv4", FLUX / "h12kv4-lean-reply-20261228/reply.pt", GROUPED, 9),
    1210: ("haidass", FLUX / "haidass-lean-reply-20261228/reply.pt", ORIGINAL, 10),
}


def fd(number):
    return Path(f"/dev/fd/{number}")


@cache
def sources():
    path = fd(5)
    raw = path.read_bytes()
    if check_output(["zhash", "-"], input=raw).decode().split()[0] != (
        "4078124920d84dd6bb374e8d5f6aae394a29dcb09aae7c5bbbbd9ebd97e76b00"
    ):
        raise ValueError("Wrong compact endpoint validator")
    compact = ModuleType("lean_compact")
    exec(compile(raw, str(path), "exec"), compact.__dict__)
    lean = ModuleType("lean_broad64")
    path = fd(6)
    raw = path.read_bytes()
    if check_output(["zhash", "-"], input=raw).decode().split()[0] != compact.LEAN:
        raise ValueError("Wrong lean checkpoint evaluator")
    exec(compile(raw, str(path), "exec"), lean.__dict__)
    scorer = lean.scorer_module(fd(7))
    ref = scorer.pinned_module(fd(8), "recurrent_moe", scorer.MODEL)
    reference = (ORIGINAL / "result.json").read_bytes()
    if check_output(["zhash", "-"], input=reference).decode().split()[0] != lean.CONTINUATION:
        raise ValueError("Wrong original Haidass receipt")
    return compact, lean, scorer, ref, json.loads(reference)


@cache
def reply_source(number):
    return fd(number).read_bytes()


def load(job, device="cuda:0"):
    """Return the native eval model and checkpoint identity; no forward pass."""
    arm, checkpoint, parent, reply_fd = CHECKPOINTS[int(job)]
    compact, lean, scorer, ref, reference = sources()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    args = SimpleNamespace(arm=arm, host="flux", step=16384, checkpoint=checkpoint)
    if reply_fd is None:
        cfg, identity, _ = compact.endpoint(args, lean, scorer, None, ref, state, reference)
    else:
        args.parent = parent / "result.json"
        args.reply_trainer = SimpleNamespace(read_bytes=lambda: reply_source(reply_fd))
        cfg, identity, _ = compact.reply_endpoint(args, lean, scorer, ref, state, reference)
    with torch.device("cpu"):
        net = scorer.model_for_scoring(ref, cfg, False)
    if not torch.equal(state["model"]["embed.weight"], state["model"]["head.weight"]):
        raise ValueError("Saved embedding and output weights differ")
    net.load_state_dict(state["model"], strict=True, assign=True)
    net.head.weight = net.embed.weight
    if reply_fd is not None and len(state["optimizer"]["state"]) != len(list(net.parameters())):
        raise ValueError("Reply optimizer does not cover every parameter")
    del state
    net.to(device).eval()
    net.head.weight = net.embed.weight
    return net, dict(identity, job=int(job), path=str(checkpoint), arm=arm, step=16384)
