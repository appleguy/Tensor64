"""Matched 4096-update attention comparisons with or without hashed phrases."""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import subprocess
from types import ModuleType

import torch


PAIR = "939ebcd3e0dd68e8e2853a7e33a167744dac138254e9bd523516810a5c1a8bc8"
REFERENCE = "c1207bff51354cdc78e698527ad0fc6d51249f95d0c791815f9fd47c57e71093"
SEEDS = {"flux": 181218, "wrx80": 181219}


def matched(ref, pilot, configs, host, phrases=False, flux_haidass=False):
    if flux_haidass and (host != "flux" or not phrases):
        raise ValueError("The additional Flux control requires hashed phrases")
    pilot.SEED = SEEDS[host]
    nets, shared, distinct = pilot.pair(ref, list(configs.values()), pkm=False, phrases=phrases)
    left, right = (net.state_dict() for net in nets)
    for name in left.keys() | right.keys():
        if name not in distinct and not torch.equal(left[name], right[name]):
            raise ValueError(f"Unmatched initial tensor {name}")
    if any((net.lexical is not None) != phrases or net.pkm is not None for net in nets):
        raise ValueError("Unexpected memory configuration")
    models = dict(zip(configs, nets, strict=True))
    if "v6" not in models:
        if flux_haidass:
            raise ValueError("Select either grouped attention or the original Flux control")
        del models["haidass"]
    elif host == "flux":
        # Always initialize the pair in pilot order, then train only the requested arm.
        del models["v6" if flux_haidass else "haidass"]
    return models, shared, distinct


def layouts(ref, grouped=None, **dimensions):
    configs = {"haidass": ref.Config.haidass(**dimensions)}
    if grouped is None:
        configs["v6"] = ref.Config.v6(**dimensions)
    else:
        configs[f"h{grouped}kv4"] = ref.Config.haidass(q_heads=grouped, kv_heads=4, **dimensions)
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pair", "model", "pilot", "reference", "batches", "root"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--host", choices=SEEDS, required=True)
    parser.add_argument("--phrases", action="store_true", help="Keep the 1128 lexical tables")
    parser.add_argument("--flux-haidass", action="store_true", help="Run only the Flux phrase Haidass control")
    parser.add_argument("--grouped", type=int, choices=(8, 12), help="Train just this four-KV Haidass layout")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source = args.pair.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != PAIR:
        raise ValueError("Unexpected trainer")
    pair = ModuleType("haidass_pair")
    exec(compile(source, "haidass_pair.py", "exec"), pair.__dict__)
    pilot = pair.module(args.pilot, "recurrent_pilot", pair.PILOT)
    ref = pair.module(args.model, "recurrent_moe", pair.MODEL)
    raw = args.reference.read_bytes()
    pilot.check(raw, REFERENCE)
    base = json.loads(raw)["common"]
    train, held, hashes, cursor = pair.stream(args.batches.read_bytes(), pilot)
    configs = layouts(ref, args.grouped)
    runtime = dict(torch=str(torch.__version__), device=torch.cuda.get_device_name())
    expected = dict(base, model_sha=pair.MODEL, pilot_sha=pair.PILOT, stream_revision=pair.SOURCE,
                    train=hashes, held=pilot.HELD, cursor_after_4096=cursor, seed=pilot.SEED,
                    config=asdict(configs["haidass"]), phrases=False)
    if args.host == "flux":
        expected.update(runtime)
    if expected != base:
        raise ValueError(f"1131 mismatch: {[k for k in expected if expected[k] != base[k]]}")
    models, shared, distinct = matched(ref, pilot, configs, args.host, args.phrases, args.flux_haidass)
    common = dict(base, **runtime, seed=pilot.SEED, pkm=False, phrases=args.phrases, pair_sha=PAIR,
                  reference_sha=REFERENCE, reference_job=1131, host=args.host,
                  matched_parameters=shared, differing_tensors=distinct)
    del common["config"]
    result = dict(common=common, configs={k: asdict(v) for k, v in configs.items()})
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists() or (not args.resume and (
            (root / "metrics.jsonl").exists() or any(root.glob("*.pt")))):
        raise FileExistsError(root)
    print("Matched 1131 stream, held and cursor", args.host, pilot.SEED, shared, list(models), flush=True)
    held = held.cuda()
    for name in list(models):
        identity = dict(common, config=result["configs"][name])
        reports = pair.arm(root, name, models.pop(name), pilot, train, held, identity, args.resume)
        if reports is None:
            return
        result[name] = reports
        gc.collect()
        torch.cuda.empty_cache()
    with (root / "result.json").open("x") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    main()
