"""Measure frozen phrase-table reliance against native CE saved at update 4096."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
from types import ModuleType

import torch


PAIR = "939ebcd3e0dd68e8e2853a7e33a167744dac138254e9bd523516810a5c1a8bc8"
REFERENCE = "c1207bff51354cdc78e698527ad0fc6d51249f95d0c791815f9fd47c57e71093"


def score(path, ref, pilot, pair, held):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    ident = state["identity"]
    report = state["reports"][-1]
    if (state["step"] != 4096 or report["step"] != 4096 or report["arm"] != path.stem
            or not ident["phrases"] or ident["pkm"] or ident["held"] != pilot.HELD
            or ident["model_sha"] != pair.MODEL or ident["pilot_sha"] != pair.PILOT
            or ident["reference_sha"] != REFERENCE or ident["pair_sha"] != PAIR
            or ident["torch"] != str(torch.__version__) or ident["device"] != torch.cuda.get_device_name()):
        raise ValueError(f"Wrong frozen control or runtime for {path}")
    cfg = ref.Config(**ident["config"])
    model = ref.RecurrentMoE(cfg, lexical_hash=True, pkm=False)
    model.load_state_dict(state["model"], strict=True)
    del state
    # Drop the lookup before H2D. The original forward skips just the lexical addition.
    model.lexical = None
    model.cuda()
    model.head.weight = model.embed.weight
    result = {}
    for length in (128, 512):
        native = report["held"][str(length)]
        off = pilot.evaluate(model, held, length, cfg.top, 1024)
        if native["targets"] != 65536 or off["targets"] != native["targets"]:
            raise ValueError("Incomplete matched panel")
        result[str(length)] = dict(native_ce=native["ce"], bypass_ce=off["ce"],
                                   delta=off["ce"] - native["ce"], targets=off["targets"],
                                   by_domain={d: off["by_domain"][d] - native["by_domain"][d]
                                              for d in pilot.DOMAINS}, routes=off["routes"],
                                   active=off["active"], min_hits=off["min_hits"], max_hits=off["max_hits"])
    return ident, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "pilot", "pair", "held", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.pair.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != PAIR:
        raise ValueError("Wrong training utilities")
    pair = ModuleType("haidass_pair")
    exec(compile(raw, "haidass_pair.py", "exec"), pair.__dict__)
    ref = pair.module(args.model, "recurrent_moe", pair.MODEL)
    pilot = pair.module(args.pilot, "recurrent_pilot", pair.PILOT)
    raw = args.held.read_bytes()
    pilot.check(raw, pilot.HELD)
    held = torch.frombuffer(bytearray(raw), dtype=torch.int32).view(3, 32, 2048).cuda()
    results = {}
    common = None
    for path in args.checkpoints:
        if path.stem in results:
            raise ValueError("Duplicate arm")
        ident, panels = score(path, ref, pilot, pair, held)
        controls = {k: ident[k] for k in ("seed", "train", "held", "cursor_after_4096", "host")}
        if common is not None and controls != common:
            raise ValueError("Mismatched runs")
        common = controls
        results[path.stem] = dict(path=str(path), config=ident["config"], held=panels)
        print(path.stem, [p["delta"] for p in panels.values()], flush=True)
        gc.collect()
    args.output.mkdir(parents=True)
    with (args.output / "result.json").open("x") as dst:
        json.dump(dict(common=common, step=4096, arms=results), dst, allow_nan=False)


if __name__ == "__main__":
    main()
