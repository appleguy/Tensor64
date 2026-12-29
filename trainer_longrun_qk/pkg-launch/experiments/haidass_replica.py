"""Change only the initialization seed in the Flux 8/8 on/off training pair."""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import subprocess
from types import ModuleType

import torch

EXTENSION = "778ff136f0fa27ae7727f0e71d348de2a6fea93542e9b0b041bea2d89911a44b"
SEED = 181220
FIRST = {4096: 0, 16384: 4096, 32768: 16384}


def prefix(reference, step):
    """Only stream and configuration metadata come from the original seed."""
    common = dict(reference, seed=SEED, train=reference["train"][:step // 128])
    if step == 4096:
        del common["cursor_after_16384"]
    return common


def parent_for(args, reference):
    first = FIRST[args.until]
    if not first:
        return None
    expected = prefix(reference, first)
    report = args.parent / "result.json"
    if args.preflight and not report.exists():
        print("Stream preflight only, future parent", first)
        return expected
    prior = json.loads(report.read_bytes())
    if prior["common"] != expected or any(
            prior[k][-1]["step"] != first or prior[k][-1]["arm"] != k for k in ("off", "on")):
        raise ValueError("Unexpected replica parent")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "pilot", "batches", "root", "pair", "extension", "reference"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--until", type=int, choices=FIRST, required=True)
    parser.add_argument("--cool", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if bool(args.parent) != bool(FIRST[args.until]) or (args.cool and args.until != 32768):
        parser.error("Parent only for continuations, cooldown only in final segment")
    raw = args.extension.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != EXTENSION:
        raise ValueError("Wrong schedule implementation")
    ext = ModuleType("lean_extension")
    exec(compile(raw, "lean_extension.py", "exec"), ext.__dict__)
    raw = args.pair.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != ext.PAIR:
        raise ValueError("Wrong paired trainer")
    pair = ModuleType("haidass_pair")
    exec(compile(raw, "haidass_pair.py", "exec"), pair.__dict__)
    ref = pair.module(args.model, "recurrent_moe", pair.MODEL)
    pilot = pair.module(args.pilot, "recurrent_pilot", pair.PILOT)
    raw = args.reference.read_bytes()
    pilot.check(raw, ext.REFERENCE)
    original = json.loads(raw)["common"]
    cfg = ref.Config.haidass()
    if (original["seed"] != pilot.SEED or original["seed"] == SEED
            or original["torch"] != str(torch.__version__) or original["config"] != asdict(cfg)
            or original["model_sha"] != pair.MODEL or original["pilot_sha"] != pair.PILOT
            or original["stream_revision"] != pair.SOURCE or original["held"] != pilot.HELD):
        raise ValueError("Wrong original recipe")
    pilot.SEED = SEED
    parent = parent_for(args, original)
    train, held, hashes, cursor = pair.stream(args.batches.read_bytes(), pilot, parent,
                                            until=max(16384, args.until))
    if args.until == 32768:
        pilot.check("".join(hashes[128:]).encode(), ext.LATE_BATCHES)
        common = dict(parent, train=hashes, cursor_after_32768=cursor)
    else:
        common = prefix(original, args.until)
        if hashes != common["train"] or cursor != common[f"cursor_after_{args.until}"]:
            raise ValueError("Stream or cursor differs from 1135")
    if args.cool:
        common["cooldown"] = dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear")
        ext.install_cooldown(pair, pilot)
    print("Seed", SEED, "batches", FIRST[args.until] // 128 + 1, "through", len(hashes),
          "cursor", cursor, flush=True)
    nets = pair.models(ref, cfg, SEED)
    if args.preflight:
        print("Matched body", {k: sum(p.numel() for p in m.parameters()) for k, m in nets.items()})
        return
    root = args.root
    if args.parent and root.resolve() == args.parent.resolve():
        raise ValueError("Use a distinct continuation root")
    if (root / "result.json").exists() or (root.exists() and not args.resume and any(root.iterdir())):
        raise FileExistsError(root)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != original["device"]:
        raise ValueError("Expected single original device")
    root.mkdir(parents=True, exist_ok=True)
    result = dict(common=common)
    held = held.cuda()
    for arm in ("off", "on"):
        identity = dict(common, pkm=arm == "on")
        continuing = args.resume and (root / (arm + ".pt")).exists()
        reports = pair.arm(root, arm, nets.pop(arm), pilot, train, held, identity, continuing, args.parent)
        if reports is None:
            return
        result[arm] = reports
        gc.collect()
        torch.cuda.empty_cache()
    with (root / "result.json").open("x") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    main()
