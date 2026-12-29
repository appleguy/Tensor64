"""Restore a completed recurrent-memory arm and consume fresh WRX batches 289–320."""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import torch

FIRST_STEP, LAST_STEP = 4096, 8192
READS = (5120, 6144, LAST_STEP)
OFF_RECEIPT = "e5a15d1690611c8f4eeebca0ff8bdb2b7722430d3d3db7091299b394f0826437"
ZERO_RECEIPT = "04f74f01f3d510a9d8678d0fb3bb8954eb848ffa89a1aa2292f9eee6c20e2b7e"
T1 = "8c3866dc1a6164133986e6b8c161adf45fa443e2ef2672355c27c54d9af08671"
MEMORY = "226d83825c57841973e40f1558a0ab486f5e8c31e1d8b7a58bac85746e894ac0"
ROOT = Path("/srv/wNVM/t64")
PARENTS = {
    "off": ROOT / "h12kv4-pkm-off-20261229",
    "zero": ROOT / "h12kv4-pkm-zero-20261229",
    "fast": ROOT / "h12kv4-pkm-fast-20261229",
    "both": ROOT / "h12kv4-pkm-both-20261229",
}


def parent_state(args, memory, pair):
    arm = "off" if args.parent == "off" else "on"
    folder = PARENTS[args.parent]
    receipt_pin = {"off": OFF_RECEIPT, "zero": ZERO_RECEIPT}.get(args.parent, args.parent_receipt)
    raw = (folder / "result.json").read_bytes()
    if not receipt_pin or pair.digest(raw) != receipt_pin:
        raise ValueError("Wrong completed parent receipt")
    report = json.loads(raw)
    common = report["common"]
    off_raw = (PARENTS["off"] / "result.json").read_bytes()
    if pair.digest(off_raw) != OFF_RECEIPT:
        raise ValueError("Wrong matched control receipt")
    off = json.loads(off_raw)["common"]
    varied = {"config", "pkm", "pair_sha", "value_lr_scale", "value_init"}
    if ({k: v for k, v in common.items() if k not in varied}
            != {k: v for k, v in off.items() if k not in varied}):
        raise ValueError("Parent data or training settings differ from matched control")
    placement = {"off": "early", "zero": "early", "fast": "late", "both": "early+late"}[args.parent]
    config = dict(off["config"], pkm_placement=placement)
    if args.parent == "both":
        config.update(pkm_heads=4, picks=4)
    if (common["config"] != config or common["pkm"] != (arm == "on")
            or common.get("value_lr_scale", 1) != (4 if args.parent == "fast" else 1)
            or common.get("value_init") != ("zero" if args.parent == "zero" else None)
            or common["pair_sha"] != (memory.FAST_PAIR if args.parent == "fast" else memory.PAIR)):
        raise ValueError("Wrong parent memory treatment")
    path = folder / (arm + ".pt")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (state["identity"] != common or state["step"] != FIRST_STEP
            or state["reports"] != report[arm] or state["reports"][-1]["step"] != FIRST_STEP
            or state["reports"][-1]["arm"] != arm or not state["optimizer"]["state"]
            or any(state[k] is None for k in ("cpu_rng", "cuda_rng"))
            or not torch.equal(state["model"]["embed.weight"], state["model"]["head.weight"])):
        raise ValueError("Parent checkpoint does not contain the completed training state")
    return arm, path, state


def batches(args, memory, pair, identity):
    t1 = pair.module(args.t1, "t1", T1)
    parent_receipt = ROOT / "h12kv4-lean-32768-20261228/result.json"
    raw = parent_receipt.read_bytes()
    if pair.digest(raw) != memory.PARENT:
        raise ValueError("Wrong 1191 receipt")
    seen = set(json.loads(raw)["common"]["train"]) | set(identity["train"])
    start = identity["cursor_after_36864"]
    torch.set_num_threads(2)
    text = t1.Text(args.tokenizer)
    stream = t1.Stream(text, cursor=start)
    train, hashes = [], []
    for batch_id in range(289, 321):
        batch, end = stream.batch(batch_id)
        digest = pair.digest(batch.numpy().astype("<i4", copy=False).tobytes())
        if tuple(batch.shape) != (3, 128, 2048) or digest in seen:
            raise ValueError(f"Invalid or repeated batch {batch_id}")
        seen.add(digest)
        train.append(batch)
        hashes.append(digest)
    held, _ = t1.Stream(text, held=True).batch(0)
    if (tuple(held.shape) != (3, 32, 2048)
            or pair.digest(held.numpy().astype("<i4", copy=False).tobytes()) != identity["held"]
            or any(end[domain][0] <= cursor[0] for domain, cursor in start.items())):
        raise ValueError("Held digest or source cursor mismatch")
    return train, held, hashes, end


def cpu_restore(pair, net, state):
    weights = state["model"]
    net.load_state_dict(weights, strict=True, assign=True)
    net.head.weight = net.embed.weight
    opt = pair.make_optimizer(net, state["identity"].get("value_lr_scale", 1))
    opt.load_state_dict(state["optimizer"])
    expected = [8e-4, 3.2e-3] if state["identity"].get("value_lr_scale") == 4 else [8e-4]
    if [group["lr"] for group in opt.param_groups] != expected or not opt.state:
        raise ValueError("Wrong restored optimizer or schedule")
    torch.set_rng_state(state["cpu_rng"])
    if not torch.equal(torch.get_rng_state(), state["cpu_rng"]):
        raise ValueError("CPU RNG restore failed")
    print(json.dumps(dict(step=state["step"], groups=len(opt.param_groups), lr=expected,
                          optimizer_slots=len(opt.state), parameters=sum(p.numel() for p in net.parameters()),
                          cuda_rng_bytes=state["cuda_rng"].numel())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=PARENTS, required=True)
    parser.add_argument("--parent-receipt", help="Required digest for a fast or both parent")
    for key in ("memory", "pair", "pilot", "model", "reply"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("t1", "tokenizer", "root"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not all((args.t1, args.tokenizer, args.root)):
        parser.error("Training requires --t1, --tokenizer and --root")
    # This pair revision exposes the shared resume window and keeps the ordinary
    # AdamW path when the saved arm has no separate value-rate group.
    args.fast_values = True
    raw = args.memory.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != MEMORY:
        raise ValueError("Wrong recurrent memory driver")
    memory = ModuleType("recurrent_memory")
    exec(compile(raw, "recurrent_memory.py", "exec"), memory.__dict__)
    pair, pilot, ref, reply, pair_sha = memory.modules(args)
    arm, source, state = parent_state(args, memory, pair)
    original = state["identity"]
    cfg = ref.Config(**original["config"])
    with torch.device("meta" if args.preflight else "cpu"):
        net = ref.RecurrentMoE(cfg, pkm=original["pkm"])
    widths = reply.install_profile(net, "late4")
    if widths != original["layer_fanout"]:
        raise ValueError("Wrong expert fanout")
    if args.preflight:
        cpu_restore(pair, net, state)
        return

    root = args.root
    if root.resolve() in {folder.resolve() for folder in PARENTS.values()}:
        raise ValueError("Choose a separate continuation output root")
    if (root / "result.json").exists() or (not args.resume and root.exists()):
        raise FileExistsError(root)
    if args.resume and not (root / source.name).is_file():
        raise FileNotFoundError(root / source.name)
    del state
    train, held, hashes, end = batches(args, memory, pair, original)
    identity = dict(original, train=original["train"] + hashes, cursor_after_8192=end)
    pilot.SEED = original["seed"]
    pair.window = lambda _: (FIRST_STEP, READS)
    pair.SAVES += READS
    pair.panels = partial(memory.panels, reply=reply, widths=widths)
    root.mkdir(exist_ok=args.resume)
    reports = pair.arm(root, arm, net, pilot, train, held.cuda(), identity, args.resume, source.parent)
    if reports is None:
        return 75
    with (root / "result.json").open("x") as out:
        json.dump({"common": identity, arm: reports, "source": str(source), "resume_pair_sha": pair_sha,
                   "first_batch": 289, "last_batch": 320}, out, allow_nan=False)


if __name__ == "__main__":
    sys.exit(main())
