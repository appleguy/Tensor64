"""Apply the frozen 1132 answer-swap measure to missing lean layouts only."""
import argparse
import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
import subprocess
from types import ModuleType

import torch
from tokenizers import Tokenizer


ASSOCIATION = "32b9ddfd915dcf73cdfebb48812e4cc22239f2f5a2413cbd0d17769eeed2ca63"
MODEL = "5f318a341bb7aa7451489488afc6ae4249b88b275cd02e2bfc4f41bf5ef1c4af"
RESULTS = {
    "wrx80": {
        "haidass": "609a63e49a474d9b7c9c882f09f37adc72dc7062edc019e85448a69a9440bc03",
        "v6": "609a63e49a474d9b7c9c882f09f37adc72dc7062edc019e85448a69a9440bc03",
        "h12kv4": "ea62d87fa9570684c3f30cd73ecb1d0d4759258520c06b35393e61e629b6e4c8",
        "h8kv4": "d7b7e4d330097eef525dd0b49ffafed306f19e3d9327cddcd351145c62c9c771",
    },
    "flux": {
        "v6": "cd927ee3db504eef2fd2271f125f491f88b87eb721a18829b6c1742358e8cf5d",
        "h12kv4": "609444171ea7c78aa9b29712f0bafea113e7cf94d1361fd6107f6df4fe3c7920",
        "h8kv4": "014c7d445ac9cb1559767f4dfc0cfb44567510d3ae166d06b4ed5096ff68ffc5",
    },
}


def load_model(assoc, ref, host, name, path):
    digest = RESULTS[host][name]
    result = json.loads(assoc.checked((path.parent / "result.json").read_bytes(), digest))
    cfg = ref.Config(**result["configs"][name])
    expected = dict(result["common"], config=asdict(cfg))
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (state["step"] != 4096 or result[name][-1]["step"] != 4096
            or state["identity"] != expected or expected["reference_sha"] != assoc.RESULT
            or expected["host"] != host or expected["model_sha"] != MODEL
            or expected["pkm"] or expected["phrases"]):
        raise ValueError(f"Unmatched lean endpoint {name}")
    # Initialize the nonpersistent RoPE rates on CPU before assigning mmap weights.
    net = ref.RecurrentMoE(cfg, pkm=False)
    net.load_state_dict(state["model"], strict=True, assign=True)
    net.head.weight = net.embed.weight
    return net.eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "association", "measure", "facts", "pyra"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--host", choices=RESULTS, required=True)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    inputs = dict(item.split("=", 1) for item in args.arm)
    if len(inputs) != len(args.arm) or not inputs.keys() <= RESULTS[args.host].keys():
        parser.error("Duplicate arm or existing control")
    if not args.preflight and (args.output is None or args.output.exists()):
        parser.error("Supply a new output root")

    raw = args.association.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != ASSOCIATION:
        raise ValueError("Unexpected association scorer")
    assoc = ModuleType("haidass_association")
    exec(compile(raw, str(args.association), "exec"), assoc.__dict__)
    ref = assoc.module(args.model, "recurrent_moe", MODEL)
    measure = assoc.module(args.measure, "fact_assignment", assoc.MEASURE)
    tsv = assoc.checked(args.facts.read_bytes(), measure.FACTS_SHA).decode()
    facts = list(csv.DictReader(io.StringIO(tsv, newline=""), delimiter="\t"))
    tokenizer = Tokenizer.from_str(assoc.checked(args.pyra.read_bytes(), assoc.PYRA).decode())
    arms = {}
    for name, source in inputs.items():
        net = load_model(assoc, ref, args.host, name, Path(source))
        if args.preflight:
            print(name, sum(p.numel() for p in net.parameters()), "parameters", flush=True)
            del net
            continue
        net.cuda()
        net.head.weight = net.embed.weight
        reader = assoc.Reader(net, tokenizer, False)
        rows = assoc.score(reader, measure, facts)
        summary = assoc.summarize(rows)
        arms[name] = dict(**rows, summary=summary, longest=reader.longest,
                          checkpoint=source, source_result=RESULTS[args.host][name])
        print(name, reader.longest, len(summary["both_forms"]["positive"]), flush=True)
        del reader, net
    if args.preflight:
        return
    report = dict(step=4096, host=args.host, pyra=assoc.PYRA, measure=assoc.MEASURE,
                  facts=measure.FACTS_SHA, pairs=len(measure.PAIRS), total_limit=128,
                  precision="BF16, FP32 log-softmax", arms=arms)
    args.output.mkdir()
    with (args.output / "association.json").open("x") as out:
        json.dump(report, out, allow_nan=False)


if __name__ == "__main__":
    main()
