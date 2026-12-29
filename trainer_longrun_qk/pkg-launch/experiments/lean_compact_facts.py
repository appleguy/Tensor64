"""Score supplied facts on the Flux 16384 pair or one matched 32768 endpoint."""

import argparse
import csv
import io
import json
from pathlib import Path
from subprocess import check_output

import torch
from tokenizers import Tokenizer


ASSOCIATION = "32b9ddfd915dcf73cdfebb48812e4cc22239f2f5a2413cbd0d17769eeed2ca63"
FACT_READER = "6645a7c96288c4ef1926860716c7dfaca76ab5b4c5b5bf1e3635ef5cf9cd93d1"
LEAN = "f4dfb8a674dc2fc62c87bbc42eb38665761ce86d3c661272ed8bf3269ca6a145"
LEAN_COMPACT = "29643375c56bf06a062030b5c165276c7057f5494f901fba036917accc8ea825"
LEAN_LATE = "1ed32118b9609919ac32f73a338e3c21ea1f06da766ad4b285b71d3b755c9fbe"
WRX_GGML = "8b7f59d14ec263a95a49db9bb5d3239bf62ea1d1e52550db5e67e62754451d71"
WRX_CONTROLS = {
    "h12kv4": ("4b839be69cabf33cb856ac385e165acb91efe5ba1364eb3c872c64f072256bf6", 1199, 1202),
    "haidass": ("c5154e5a0adafb1c2ba883b032036d25af784204119dc9e8f708291d9cca9f22", 1200, 1203),
}


def digest(raw):
    return check_output(["zhash", "-"], input=raw).decode().split()[0]


def preflight_panel(reader, assoc, measure, facts):
    """Check the actual prompt boundaries without computing any logits."""
    for field in assoc.FORMS.values():
        texts = [f"Question: {row[field]}\nAnswer:" for row in facts]
        prompts, keys = measure.statement_inputs(texts, facts, measure.PAIRS)
        if len(prompts) != 258 or len(keys) != 258:
            raise ValueError("Expected 258 supplied prompts per wording")
        lengths = list(map(lambda p: len(reader.tok_encode(p)), prompts))
        if min(lengths) == 0 or max(lengths) + 40 > 128:
            raise ValueError("Supplied prompt and extraction cap exceed 128")
        reader.longest = max(reader.longest, max(lengths))
        measure.statement_likelihoods(reader, texts, facts)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("association", "fact-reader", "measure", "facts", "pyra", "lean", "lean-compact",
                "compact", "scorer", "model", "ggml", "reference"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--host", choices=("flux", "wrx80"), default="flux")
    candidates = parser.add_mutually_exclusive_group(required=True)
    candidates.add_argument("--h12kv4", type=Path)
    candidates.add_argument("--haidass", type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--off", type=Path, help="Matched 16384 Haidass checkpoint")
    inputs.add_argument("--prior-result", type=Path, help="The 32768 candidate's 16384 result.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    step = 32768 if args.prior_result else 16384
    layout = "haidass" if args.haidass else "h12kv4"
    if args.host == "wrx80" and not args.prior_result:
        parser.error("WRX requires a 32768 continuation with --prior-result")
    if args.host == "flux" and args.haidass:
        parser.error("Use --h12kv4 for Flux")
    if not args.preflight and (args.output is None or args.output.exists()):
        parser.error("Scoring requires a new --output directory")

    from types import ModuleType

    raw = args.association.read_bytes()
    if digest(raw) != ASSOCIATION:
        raise ValueError("Wrong Haidass association source")
    assoc = ModuleType("haidass_association")
    exec(compile(raw, str(args.association), "exec"), assoc.__dict__)
    fact_reader = assoc.module(args.fact_reader, "lean_association", FACT_READER)
    measure = assoc.module(args.measure, "fact_assignment", assoc.MEASURE)
    lean = assoc.module(args.lean, "lean_broad64", LEAN_LATE if args.prior_result else LEAN)
    transform = assoc.module(args.lean_compact, "lean_compact", LEAN_COMPACT)
    compact = assoc.module(args.compact, "compact_eval", transform.COMPACT)
    scorer = lean.scorer_module(args.scorer)
    ref = assoc.module(args.model, "recurrent_moe", scorer.MODEL)
    if args.host == "wrx80":
        compact.LIB = WRX_GGML
    codec = compact.ReferenceCodec(args.ggml)
    tok = Tokenizer.from_str(assoc.checked(args.pyra.read_bytes(), assoc.PYRA).decode())
    raw = assoc.checked(args.facts.read_bytes(), measure.FACTS_SHA)
    facts = list(csv.DictReader(io.StringIO(raw.decode(), newline=""), delimiter="\t"))
    if len(measure.PAIRS) != 43 or len({i for pair in measure.PAIRS for i in pair}) != 86:
        raise ValueError("Wrong disjoint fact pairs")

    class Reader(assoc.Reader):
        first_line = fact_reader.first_line

    if args.preflight:
        class PreflightReader(Reader):
            def _loglikelihood_tokens(self, requests):
                return [(0.0, False)] * len(requests)

        reader = PreflightReader(None, tok, False)
        preflight_panel(reader, assoc, measure, facts)
        probe = torch.linspace(-1, 1, 512).reshape(1, 512)
        for kind in transform.KINDS:
            if torch.equal(probe, codec.roundtrip(probe, kind)):
                raise ValueError(f"Expected a quantization change for {kind}")
        print("Supplied panel: 258 prompts per wording, max prompt", reader.longest)

    control = json.loads(assoc.checked(args.reference.read_bytes(), lean.CONTINUATION))
    arms = {}
    names = (layout,) if args.prior_result else ("off", layout)
    parent_raw = args.prior_result.read_bytes() if args.prior_result else None
    control_jobs = {}
    if args.host == "wrx80":
        parent_sha, native_facts, compact_endpoint = WRX_CONTROLS[layout]
        assoc.checked(parent_raw, parent_sha)
        control_jobs = dict(native_facts=native_facts, compact_endpoint=compact_endpoint)
    for name in names:
        path = getattr(args, name)
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if name == "off":
            cfg = ref.Config.haidass()
            identity = scorer.checkpoint_identity(state, cfg, name)
            if identity != dict(control["common"], pkm=False):
                raise ValueError("Wrong Flux 1135 off checkpoint")
            source = lean.CONTINUATION
        else:
            _, (cfg,) = lean.pair_layouts(ref, args.host, name, step)
            raw = path.with_name("result.json").read_bytes()
            if args.prior_result:
                lean.late_identity(state, cfg, args.host, name, json.loads(raw), control["common"],
                                   parent_raw, assoc.checked)
            else:
                lean.continuation_identity(state, cfg, "flux", name, json.loads(raw), control["common"])
            source = digest(raw)

        with torch.device("meta" if args.preflight else "cpu"):
            net = scorer.model_for_scoring(ref, cfg, False)
        net.load_state_dict(state["model"], strict=True, assign=args.preflight)
        net.head.weight = net.embed.weight
        if args.prior_result and len(state["optimizer"]["state"]) != len(list(net.parameters())):
            raise ValueError("Incomplete 32768 optimizer")
        del state
        attention, ffn, tied = transform.selected(net)
        if args.preflight:
            print(name, step, source, len(attention), len(ffn), tied.numel())
            del attention, ffn, tied, net
            continue

        tied_master = tied.detach().clone()
        transform.roundtrip(attention + ffn, codec, "q4_k")
        del attention, ffn, tied
        net.cuda().eval()
        net.head.weight = net.embed.weight
        for kind in transform.KINDS:
            net.embed.weight.copy_(codec.roundtrip(tied_master, kind))
            label = kind.replace("_k", "_K")
            reader = Reader(net, tok, False)
            result = dict(checkpoint=str(path), source_identity=source, compact_tied=label,
                          compact_body="q4_K", summary={})
            for mode in ("statement", "extract"):
                rows, summary = fact_reader.supplied(reader, assoc, measure, facts, extract=mode == "extract")
                result[mode] = rows
                result["summary"].update({mode + "." + key: value for key, value in summary.items()})
            arms[f"{name}.{label}"] = result
            del reader
        del net, tied_master

    if not args.preflight:
        args.output.mkdir()
        report = dict(step=step, host=args.host, pyra=assoc.PYRA, measure=assoc.MEASURE,
                      facts=measure.FACTS_SHA, pairs=len(measure.PAIRS), total_limit=128,
                      precision="BF16, FP32 log-softmax", ggml_library_zhash=compact.LIB, arms=arms)
        if control_jobs:
            report.update(control_jobs=control_jobs, parent_result=parent_sha)
        with (args.output / "transfer.json").open("x") as out:
            json.dump(report, out, allow_nan=False)


if __name__ == "__main__":
    main()
