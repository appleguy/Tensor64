"""Compare late and shared early+late reads against the saved 1142 early arm."""
import argparse
from dataclasses import asdict
from functools import partial
import gc
import json
from pathlib import Path
import subprocess
from types import ModuleType

import torch


PAIR = "939ebcd3e0dd68e8e2853a7e33a167744dac138254e9bd523516810a5c1a8bc8"
READER = "5c30dad29195f395890b2c994cf2c79d0181949bc4681337137a8bba975e7bc5"
ORIGINAL = "5c4b95b26726d5121d5990181d854c920acce173759b02a255b558c4a2f42ad7"
REFERENCE = "b68b45242b0da12981efed62c99527299bb7e2d3c625fcf88fd9c4ba6c17c770"
MODEL = "18c29d356355a3d60c9afd8c9910949156291d2e5ac29874d7d82f9b084f0ec3"
ARMS = ("late", "early+late")


def aligned(control, pilot, pair, hashes, cursor):
    expected = dict(model_sha=ORIGINAL, pair_sha=PAIR, reader_sha=READER,
                    pilot_sha=pair.PILOT, stream_revision=pair.SOURCE,
                    train=hashes, held=pilot.HELD, cursor_after_4096=cursor,
                    rows=4, micro=2, steps_per_batch=128, train_length=512,
                    balance=.01, seed=pilot.SEED, phrases=False, pkm=True)
    for key, value in expected.items():
        if control[key] != value:
            raise ValueError(f"1142 mismatch in {key}")


def matched(original, ref, pilot, config, count):
    def build(module, cfg):
        torch.manual_seed(pilot.SEED)
        net = module.RecurrentMoE(cfg, lexical_hash=True, pkm=True)
        net.lexical = None  # Match 1142's RNG draws before the memory constructor.
        if net.head.weight is not net.embed.weight or sum(p.numel() for p in net.parameters()) != count:
            raise ValueError("Different tie or parameter count")
        return net

    if config["pkm_query_half_layernorm"]:
        raise ValueError("Expected original 1142 queries")
    baseline = build(original, original.Config(**config)).state_dict()
    nets = {}
    for name in ARMS:
        cfg = ref.Config(**config, pkm_placement=name)
        net = build(ref, cfg)
        state = net.state_dict()
        if state.keys() != baseline.keys() or any(not torch.equal(v, baseline[k]) for k, v in state.items()):
            raise ValueError("Initial model or shared memory differs from 1142")
        nets[name] = (net, asdict(cfg))
    return nets


def subset(pilot, net, held, length, top, tokens, sites):
    # Keep pilot.evaluate's original routing hooks on the same model.
    net.forward = partial(net.forward, pkm_sites=sites)
    try:
        return pilot.evaluate(net, held, length, top, tokens)
    finally:
        del net.forward


def panels(pilot, net, held, top, tokens=1024, *, sites, reader):
    """Count the shared table's actual row IDs separately in forward visit order."""
    bank = net.pkm
    result = {}
    for length in (128, 512):
        rows = []
        hook = bank.values.register_forward_pre_hook(
            lambda _, args: rows.append(args[0].detach().flatten()))
        try:
            read = pilot.evaluate(net, held, length, top, tokens)
        finally:
            hook.remove()
        expected = read["targets"] * bank.heads * bank.picks
        size = bank.values.num_embeddings
        if len(rows) * tokens != len(sites) * read["targets"]:
            raise ValueError("Missing site visits")
        counts = [torch.bincount(torch.cat(rows[i::len(sites)]), minlength=size).cpu()
                  for i in range(len(sites))]
        if any(int(v.sum()) != expected for v in counts):
            raise ValueError("Missing PKM picks")
        total = sum(counts)
        read["pkm"] = dict(picks=int(total.sum()), unique=int(total.count_nonzero()),
                           rows=size, max_hits=int(total.max()),
                           by_site={s: reader.Meter.distribution(v)
                                    for s, v in zip(sites, counts, strict=True)})
        read["bypass"] = subset(pilot, net, held, length, top, tokens, ())
        result[str(length)] = read
    return result


def endpoint(pilot, net, held, top, sites, final, tokens=1024):
    """Index by the retained sites. Reuse native and all-off passes."""
    result = {}
    for length, read in final.items():
        scores = {"none": read["bypass"], "+".join(sites): {"ce": read["ce"]}}
        if len(sites) == 2:
            for site in sites:
                scores[site] = subset(pilot, net, held, int(length), top, tokens, (site,))
        result[length] = {key: value["ce"] for key, value in scores.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "original", "pilot", "pair", "reader", "batches", "reference", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source = args.pair.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != PAIR:
        raise ValueError("Unexpected pair trainer")
    pair = ModuleType("haidass_pair")
    exec(compile(source, "haidass_pair.py", "exec"), pair.__dict__)
    pilot = pair.module(args.pilot, "recurrent_pilot", pair.PILOT)
    reader = pair.module(args.reader, "pkm_frozen", READER)
    original = pair.module(args.original, "early_reference", ORIGINAL)
    ref = pair.module(args.model, "recurrent_moe", MODEL)
    reference = args.reference.read_bytes()
    if pair.digest(reference) != REFERENCE:
        raise ValueError("Unexpected 1142 result")
    baseline = json.loads(reference)
    train, held, hashes, cursor = pair.stream(args.batches.read_bytes(), pilot)
    aligned(baseline["common"], pilot, pair, hashes, cursor)
    config = baseline["configs"]["original"]
    early = baseline["original"][-1]
    nets = matched(original, ref, pilot, config, early["parameters"])
    common = dict(baseline["common"], model_sha=MODEL, reference_sha=REFERENCE,
                  reference_job=1142, device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    result = dict(common=common, configs={}, endpoint_ce={})
    args.root.mkdir(parents=True, exist_ok=True)
    if (args.root / "result.json").exists() or (not args.resume and any(
            (args.root / filename).exists() for filename in ("metrics.jsonl", "late.pt", "early+late.pt"))):
        raise FileExistsError("Use an unused root")
    held = held.cuda()
    print("Matched 1142 all seeded tensors, 32 batches, cursor and held", flush=True)
    for name in ARMS:
        net, cfg = nets.pop(name)
        sites = tuple(name.split("+"))
        result["configs"][name] = cfg
        # Only replace the held reader in this isolated copy of the pinned trainer.
        pair.panels = partial(panels, sites=sites, reader=reader)
        reports = pair.arm(args.root, name, net, pilot, train, held,
                           dict(common, config=cfg), resume=args.resume)
        if reports is None:
            return
        result[name] = reports
        result["endpoint_ce"][name] = endpoint(pilot, net, held, cfg["top"], sites, reports[-1]["held"])
        del net
        gc.collect()
        torch.cuda.empty_cache()
    with (args.root / "result.json").open("x") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    main()
