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
T1 = "57514769cdef5cfa561fc0517eec2c8036d5048773554afe531c3ac2a7128329"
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
    original = (host, name) == ("flux", "haidass")
    digest = assoc.RESULT if original else RESULTS[host][name]
    result = json.loads(assoc.checked((path.parent / "result.json").read_bytes(), digest))
    cfg = ref.Config.haidass() if original else ref.Config(**result["configs"][name])
    expected = dict(result["common"], config=asdict(cfg))
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if original:
        if state["step"] != 4096 or state["identity"] != dict(expected, pkm=False):
            raise ValueError("Wrong 1131 off state")
    elif (state["step"] != 4096 or result[name][-1]["step"] != 4096
            or state["identity"] != expected or expected["reference_sha"] != assoc.RESULT
            or expected["host"] != host or expected["model_sha"] != MODEL
            or expected["pkm"] or expected["phrases"]):
        raise ValueError(f"Unmatched lean endpoint {name}")
    # Initialize the nonpersistent RoPE rates on CPU before assigning mmap weights.
    net = ref.RecurrentMoE(cfg, pkm=False)
    net.load_state_dict(state["model"], strict=True, assign=True)
    net.head.weight = net.embed.weight
    return net.eval()


def extension_reader(assoc, reader, ref, host, label, path, tokenizer, reference, preflight,
                     parent_result=None):
    """Score the three lean continuations, with the original 1135 stream as prefix."""
    _, digest = assoc.ENDPOINTS[16384]
    control = json.loads(assoc.checked(reference.read_bytes(), digest))["common"]
    raw = (path.parent / "result.json").read_bytes()
    result = json.loads(raw)
    common = result["common"]
    cfg = ref.Config(**result["configs"][label])
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    matched = ("train", "held", "cursor_after_4096", "cursor_after_16384", "optimizer",
               "model_sha", "pilot_sha", "stream_revision", "precision", "micro", "train_length")
    step = 16384
    parent = result
    if parent_result is not None:
        step = 32768
        parent_raw = parent_result.read_bytes()
        parent = json.loads(assoc.checked(parent_raw, result["parent_result"]))
        train = common["train"]
        # Same ordered continuation as lean_extension.LATE_BATCHES.
        assoc.checked("".join(train[128:]).encode(),
                      "26127049508dbb6379b119f56eafb68e7b1e2bdbd66a705c26e5759587b793e9")
        if (len(train) != 256 or len(set(train)) != 256 or not common.get("cursor_after_32768")
                or common != dict(parent["common"], train=train, cursor_after_32768=common["cursor_after_32768"])
                or result["configs"] != parent["configs"] or parent["reference_result"] != digest):
            raise ValueError("Wrong 32768 continuation")
    if (result["reference_result"] != digest or parent["parent_result"] != RESULTS[host][label]
            or common["host"] != host or common["seed"] != (181219 if host == "wrx80" else 181218)
            or common["pkm"] or common["phrases"] or common["model_sha"] != MODEL
            or any(parent["common"][k] != control[k] for k in matched)
            or (cfg.q_heads, cfg.kv_heads) != ((8, 8) if label == "haidass" else (12, 4))
            or state["identity"] != dict(common, config=asdict(cfg))
            or state["step"] != step or [r["step"] for r in parent[label][-2:]] != [8192, 16384]
            or [r["step"] for r in result[label][-2:]] != [step - 8192, step]):
        raise ValueError("Expected the matched lean extension")
    net = ref.RecurrentMoE(cfg, pkm=False).eval()
    net.load_state_dict(state["model"], strict=True, assign=True)
    if not preflight:
        net.cuda()
    net.head.weight = net.embed.weight
    pin = subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]
    return reader(net, tokenizer, False), step, pin


def transfer_reader(assoc, reader, ref, t1, label, path, tokenizer, preflight):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if t1:
        recipe = state["recipe"]
        step = int(label)
        if (step not in t1.STEPS or state["step"] != step or recipe["name"] != "T1"
                or recipe["engine"] != t1.ENGINE or recipe["tokenizer"] != assoc.PYRA
                or recipe["origin"] != "random" or recipe["vocab_size"] != 16384
                or recipe["study"] != "t1.pretraining.compass"):
            raise ValueError("Wrong T1 transfer checkpoint")
        net = ref.build(False, "cpu" if preflight else "cuda", vocab_size=16384, bos_token_id=None).eval()
        net.config.pad_token_id = 0
        net.load_state_dict(state["model"], strict=True)
        return reader(t1.T1(net), tokenizer, False), step, state["revision"]
    step = 16384
    _, digest = assoc.ENDPOINTS[step]
    common = json.loads(assoc.checked((path.parent / "result.json").read_bytes(), digest))["common"]
    pkm = label == "on"
    if (state["step"] != step or state["identity"] != dict(common, pkm=pkm)
            or common["phrases"] or common["config"] != asdict(ref.Config.haidass())):
        raise ValueError("Expected 1135 checkpoint")
    net = ref.RecurrentMoE(ref.Config.haidass(), pkm=pkm).eval()
    net.load_state_dict(state["model"], strict=True)
    if not preflight:
        net.cuda()
    net.head.weight = net.embed.weight
    return reader(net, tokenizer, pkm), step, digest


def first_line(reader, prompts, cap=40):
    """Use the native first-line rule with Pyra EOS and right padding."""
    replies = []
    device = reader.net.embed.weight.device
    for start in range(0, len(prompts), 16):
        live = [reader.tok_encode(p) for p in prompts[start:start + 16]]
        if any(not s or len(s) + cap > 128 for s in live):
            raise ValueError("Statement plus reply exceeds context")
        reader.longest = max(reader.longest, max(map(len, live)))
        batch = [dict(text="", tokens=[], stop=None, reason="cap") for _ in live]
        pending = list(range(len(live)))
        for _ in range(cap):
            seqs = [live[i] for i in pending]
            width = max(map(len, seqs))
            x = torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = reader.net(x, pkm=reader.pkm)[0]
            choices = logits[range(len(seqs)), [len(s)-1 for s in seqs]].argmax(-1).tolist()
            del logits
            keep = []
            for i, token in zip(pending, choices, strict=True):
                row = batch[i]
                if token == 1:
                    row.update(stop=token, reason="eos")
                    continue
                text = reader.tokenizer.decode(row["tokens"] + [token], skip_special_tokens=False)
                row["text"], lf, _ = text.partition("\n")
                if lf:
                    row.update(stop=token, reason="lf")
                    continue
                row["tokens"].append(token)
                live[i].append(token)
                keep.append(i)
            pending = keep
            if not pending:
                break
        replies.extend(batch)
    return replies


def supplied(reader, assoc, measure, facts, extract):
    rows, summary = {}, {}
    for form, field in assoc.FORMS.items():
        questions = [f"Question: {row[field]}\nAnswer:" for row in facts]
        if extract:
            rows[form] = measure.read_statements(reader, questions, facts)
        else:
            rows[form] = measure.statement_likelihoods(reader, questions, facts)
        if len(rows[form]) != 6 * len(measure.PAIRS):
            raise ValueError("Incomplete supplied panel")
        for offset, order in enumerate(("own", "ab", "ba")):
            group = [r for i, r in enumerate(rows[form]) if i % 6 // 2 == offset]
            if extract:
                counts = dict(exact=sum(r["text"].strip().casefold() == facts[r["id"]]["answer"].casefold()
                                        for r in group), capped=sum(r["reason"] == "cap" for r in group))
            else:
                margins = [(r["logp"][0] - r["logp"][1]) * (-1 if i % 2 else 1)
                           for i, r in enumerate(group)]
                counts = dict(prefer_own=sum(v > 0 for v in margins), ties=margins.count(0),
                              both_prefer_own=sum(a > 0 and b > 0 for a,b in zip(margins[::2], margins[1::2])))
            summary[form + "." + order] = dict(questions=len(group), **counts)
    return rows, summary


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "association", "measure", "facts", "pyra"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--host", choices=RESULTS, required=True)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--t1", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--parent-result", type=Path, help="16384 result for a 32768 extension")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--statements", action="store_true")
    mode.add_argument("--extract", action="store_true")
    mode.add_argument("--transfer", action="store_true")
    mode.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    if args.parent_result and not args.extension:
        parser.error("--parent-result requires --extension")
    inputs = dict(item.split("=", 1) for item in args.arm)
    allowed = set(RESULTS[args.host])
    if args.statements or args.extract:
        allowed.add("haidass")
    if args.extension:
        allowed = {"h12kv4", "haidass"} if args.host == "wrx80" else {"h12kv4"}
        if not args.reference or args.t1 or len(args.arm) != 1:
            parser.error("Extension requires one lean arm and the 1135 reference")
    elif args.transfer:
        if (args.host == "wrx80") != bool(args.t1):
            parser.error("WRX transfer requires the 1137 T1 adapter, Flux uses 1135")
        allowed = {"6144", "8192"} if args.t1 else {"off", "on"}
        if len(inputs) != (1 if args.t1 else 2):
            parser.error("Expected one T1 checkpoint or both Haidass arms")
    elif args.t1:
        parser.error("T1 is only for transfer")
    if len(inputs) != len(args.arm) or not inputs.keys() <= allowed:
        parser.error("Duplicate arm or existing control")
    if not args.preflight and (args.output is None or args.output.exists()):
        parser.error("Supply a new output root")

    raw = args.association.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != ASSOCIATION:
        raise ValueError("Unexpected association scorer")
    assoc = ModuleType("haidass_association")
    exec(compile(raw, str(args.association), "exec"), assoc.__dict__)
    t1 = assoc.module(args.t1, "t1_association", T1) if args.t1 else None
    ref = (assoc.module(args.model, "v6_throughput", t1.ENGINE) if t1 else
           assoc.module(args.model, "recurrent_moe", MODEL))
    measure = assoc.module(args.measure, "fact_assignment", assoc.MEASURE)
    tsv = assoc.checked(args.facts.read_bytes(), measure.FACTS_SHA).decode()
    facts = list(csv.DictReader(io.StringIO(tsv, newline=""), delimiter="\t"))
    tokenizer = Tokenizer.from_str(assoc.checked(args.pyra.read_bytes(), assoc.PYRA).decode())
    class Reader(assoc.Reader):
        def first_line(self, prompts, cap=40):
            return first_line(self, prompts, cap)

    arms = {}
    step = 4096
    for name, source in inputs.items():
        if args.transfer or args.extension:
            if args.extension:
                reader, step, pin = extension_reader(assoc, Reader, ref, args.host, name, Path(source),
                                                     tokenizer, args.reference, args.preflight, args.parent_result)
            else:
                reader, step, pin = transfer_reader(assoc, Reader, ref, t1, name, Path(source), tokenizer,
                                                    args.preflight)
            if args.preflight:
                print(name, step, reader.pkm, pin, flush=True)
            else:
                arm = dict(checkpoint=source, source_identity=pin, summary={})
                if args.extension:
                    arm["bare"] = assoc.score(reader, measure, facts)
                    arm["summary"].update({"bare." + k: v for k, v in assoc.summarize(arm["bare"]).items()})
                for kind in ("statement", "extract"):
                    rows, summary = supplied(reader, assoc, measure, facts, kind == "extract")
                    arm[kind] = rows
                    arm["summary"].update({kind + "." + k: v for k, v in summary.items()})
                    print(name, kind, reader.longest, flush=True)
                arms[name] = arm
            del reader
            continue
        net = load_model(assoc, ref, args.host, name, Path(source))
        if args.preflight:
            print(name, sum(p.numel() for p in net.parameters()), "parameters", flush=True)
            del net
            continue
        net.cuda()
        net.head.weight = net.embed.weight
        reader = Reader(net, tokenizer, False)
        if args.statements or args.extract:
            rows, summary = supplied(reader, assoc, measure, facts, args.extract)
        else:
            rows = assoc.score(reader, measure, facts)
            summary = assoc.summarize(rows)
        arms[name] = dict(**rows, summary=summary, longest=reader.longest,
                          checkpoint=source, source_result=RESULTS[args.host].get(name, assoc.RESULT))
        print(name, reader.longest, list(summary), flush=True)
        del reader, net
    if args.preflight:
        return
    report = dict(step=step, host=args.host, pyra=assoc.PYRA, measure=assoc.MEASURE,
                  facts=measure.FACTS_SHA, pairs=len(measure.PAIRS), total_limit=128,
                  precision="BF16, FP32 log-softmax", arms=arms)
    args.output.mkdir()
    filename = "extract.json" if args.extract else "statement.json" if args.statements else "association.json"
    if args.transfer or args.extension:
        filename = "transfer.json"
    with (args.output / filename).open("x") as out:
        json.dump(report, out, allow_nan=False)


if __name__ == "__main__":
    main()
