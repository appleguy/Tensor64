"""Haidass with and without per-half query normalization on the 1131 stream."""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import subprocess
from types import ModuleType

import torch


PAIR = "939ebcd3e0dd68e8e2853a7e33a167744dac138254e9bd523516810a5c1a8bc8"
READER = "5c30dad29195f395890b2c994cf2c79d0181949bc4681337137a8bba975e7bc5"
MODEL = "5c4b95b26726d5121d5990181d854c920acce173759b02a255b558c4a2f42ad7"
REFERENCE = "c1207bff51354cdc78e698527ad0fc6d51249f95d0c791815f9fd47c57e71093"
ARMS = ("original", "normalized")


def matched(ref, pilot, cfg):
    normalized = ref.Config(**dict(asdict(cfg), pkm_query_half_layernorm=True))
    if cfg.pkm_query_half_layernorm:
        raise ValueError("Expected original queries for the control")
    # The pilot constructs the lexical tables before PKM, then removes them.
    nets = {}
    for name, config in zip(ARMS, (cfg, normalized), strict=True):
        torch.manual_seed(pilot.SEED)
        net = ref.RecurrentMoE(config, lexical_hash=True, pkm=True)
        net.lexical = None
        if net.head.weight is not net.embed.weight:
            raise ValueError("Expected tied weights")
        nets[name] = net
    a, b = (net.state_dict() for net in nets.values())
    if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
        raise ValueError("Initial model or memory differs")
    return nets


def aligned(baseline, cfg, pilot, pair, hashes, cursor):
    config = asdict(cfg)
    if config.pop("pkm_query_half_layernorm"):
        raise ValueError("Expected unmodified control")
    expected = dict(model_sha=pair.MODEL, pilot_sha=pair.PILOT, stream_revision=pair.SOURCE,
                    seed=pilot.SEED, held=pilot.HELD, train=hashes, cursor_after_4096=cursor,
                    config=config, rows=4, micro=2, train_length=512, steps_per_batch=128,
                    balance=.01, phrases=False)
    for key, value in expected.items():
        if baseline[key] != value:
            raise ValueError(f"1131 mismatch in {key}")


@torch.no_grad()
def intervention(net, pilot, reader, held, top, prior, tokens=1024):
    bank = net.pkm
    with reader.haidass_meter(bank) as meter:
        native = pilot.evaluate(net, held, 128, top, tokens)
    if meter.tokens != prior["targets"] or native["targets"] != meter.tokens:
        raise ValueError("Incomplete native readout")
    mapping = reader.permutation(bank.values.num_embeddings, bank.keys.device)
    hook = bank.values.register_forward_pre_hook(lambda _, args: (mapping[args[0]],))
    try:
        shuffled = pilot.evaluate(net, held, 128, top, tokens)
    finally:
        hook.remove()
    if shuffled["targets"] != native["targets"]:
        raise ValueError("Unmatched shuffle")
    return dict(native=native, bypass=prior["bypass"], permuted=shuffled,
                native_minus_saved=native["ce"] - prior["ce"],
                diagnostics=meter.report(), permutation_seed=reader.SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "pilot", "pair", "reader", "batches", "reference", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    source = args.pair.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != PAIR:
        raise ValueError("Unexpected training source")
    pair = ModuleType("haidass_pair")
    exec(compile(source, "haidass_pair.py", "exec"), pair.__dict__)
    pilot = pair.module(args.pilot, "recurrent_pilot", pair.PILOT)
    reader = pair.module(args.reader, "pkm_frozen", READER)
    ref = pair.module(args.model, "recurrent_moe", MODEL)
    reference = args.reference.read_bytes()
    if pair.digest(reference) != REFERENCE:
        raise ValueError("Unexpected 1131 reference")
    baseline = json.loads(reference)["common"]
    train, held, hashes, cursor = pair.stream(args.batches.read_bytes(), pilot)
    cfg = ref.Config.haidass()
    aligned(baseline, cfg, pilot, pair, hashes, cursor)
    nets = matched(ref, pilot, cfg)
    common = dict(baseline, model_sha=MODEL, pair_sha=PAIR, reader_sha=READER,
                  reference_sha=REFERENCE, pkm=True, device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__))
    common.pop("config")
    result = dict(common=common, configs={}, frozen={})
    held = held.cuda()
    args.root.mkdir(parents=True, exist_ok=True)
    for name in ARMS:
        if (args.root / (name + ".pt")).exists() or (args.root / "metrics.jsonl").exists():
            raise FileExistsError("Use an unused output directory")
    print("Matched all 32 batches, held, cursor and initial weights", flush=True)
    for name in ARMS:
        config = dict(asdict(cfg), pkm_query_half_layernorm=name == "normalized")
        result["configs"][name] = config
        net = nets.pop(name)
        reports = pair.arm(args.root, name, net, pilot, train, held,
                           dict(common, config=config), resume=False)
        if reports is None:
            return
        result[name] = reports
        result["frozen"][name] = intervention(net, pilot, reader, held, cfg.top,
                                               reports[-1]["held"]["128"])
        del net
        gc.collect()
        torch.cuda.empty_cache()
    with (args.root / "result.json").open("x") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    main()
