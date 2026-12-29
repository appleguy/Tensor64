"""Frozen ARC-Easy validation or Everyday diagnostic. No test data or model updates."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from types import ModuleType, SimpleNamespace

import torch
from datasets import Dataset
from tokenizers import Tokenizer

ARROW = "44acbea3816c25c21610ca390fbe567dc3da48c8b5b91391224562636872474b"
EVERYDAY = "5d52afdac0a4444a8d6aef62efbb72729e7caa9c95372aa39bf73786f8c88b6d"
PYRA = "1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711"
# Data screened the pinned validation rows against both QA2 and Broad64.
EXCLUDE = (74, 90, 93, 213, 223, 317, 324, 394, 416, 510, 529, 559)
JOBS = {"flux": {"haidass": (1135, 1210), "h12kv4": (1181, 1204)},
        "wrx80": {"haidass": (1183, 1206), "h12kv4": (1182, 1205)}}


def checked(path, expected):
    blob = path.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=blob).decode().split()[0] != expected:
        raise ValueError(path)
    return blob


def module(path, name):
    mod = ModuleType(name)
    exec(compile(path.read_bytes(), str(path), "exec"), mod.__dict__)
    return mod


def reader(native, tok):
    class Lean(native.NativeLM):
        def _logits(self, inputs):
            ids = torch.zeros((len(inputs), max(map(len, inputs))), dtype=torch.long, device=self.device)
            for i, seq in enumerate(inputs):
                ids[i, :len(seq)] = torch.as_tensor(seq, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                return self.model(ids, lexical=False, pkm=False)[0]

    return Lean(torch.nn.Identity(), tok, context=128, device="cpu", batch_size=16,
                vocab=SimpleNamespace(pad=0, eos=1, bos=2, size=16384))


def panel(path, lm):
    docs = Dataset.from_buffer(checked(path, ARROW))
    if len(docs) != 570:
        raise ValueError("Expected the validation split")
    rows = []
    for i, row in enumerate(docs):
        if i in EXCLUDE:
            continue
        c = row["choices"]
        rows.append(dict(id=row["id"], prompt="Question: " + row["question"] + "\nAnswer:",
                         choices=c["text"], key=c["label"].index(row["answerKey"])))
    return rows, encode(rows, lm)


def everyday(path, lm):
    docs = json.loads(checked(path, EVERYDAY))
    if [r["id"] for r in docs] != [i for i in range(219, 317) if i not in (273, 274)]:
        raise ValueError("Unexpected Everyday IDs")
    rows, requests = [], []
    for form in ("plain", "example"):
        group = [dict(id=r["id"], form=form, prompt=r[form],
                      choices=[r["gold"], *r["foils"]], key=0) for r in docs]
        requests.extend(encode(group, lm))
        rows.extend(group)
    return rows, requests


def encode(rows, lm):
    requests = []
    for i, row in enumerate(rows):
        # Counterfactual keeps the same choices and key. Each prompt occurs once in each condition.
        other = rows[(i + 1) % len(rows)]
        row["other"] = other["id"]
        for prompt in (row["prompt"], other["prompt"]):
            for text in row["choices"]:
                prefix, tail = lm._encode_pair(prompt, " " + text)
                if not prefix or not tail or not text or len(prefix) + len(tail) > 128:
                    raise ValueError(row["id"])
                requests.append((None, prefix, tail))
    return requests


def summarize(rows, scores, answers):
    records = []
    pos = 0
    for row, gen in zip(rows, answers, strict=True):
        options = row["choices"]
        key = row["key"]
        rec = dict(id=row["id"], other_id=row["other"], key=key, answer=gen)
        for condition in ("own", "other"):
            lp = [x[0] for x in scores[pos:pos + len(options)]]
            pos += len(options)
            lengths = row.get("tokens", list(map(len, options)))
            normalized = [x / n for x, n in zip(lp, lengths, strict=True)]
            rec[condition] = dict(logp=lp, norm=normalized)
            for field, vals in (("acc", lp), ("acc_norm", normalized)):
                # Everyday always stores the key first. Count tied maxima as misses.
                rec[condition + "_" + field] = (vals.index(max(vals)) == key and
                                                ("form" not in row or vals.count(max(vals)) == 1))
                rec[condition + "_" + field + "_tie"] = vals.count(max(vals)) > 1
        if "form" in row:
            rec.update(form=row["form"], tokens=row["tokens"])
        text = gen["text"].strip().casefold()
        rec.update(exact=text == options[key].strip().casefold(), blank=not text,
                   capped=gen["reason"] == "cap", generated=len(gen["tokens"]) + int(gen["stop"] is not None))
        records.append(rec)
    if pos != len(scores):
        raise ValueError("Unpaired likelihoods")
    counts = {k: sum(r[k] for r in records) for k, v in records[0].items() if type(v) is bool}
    return dict(records=records, counts=dict(counts, n=len(rows), generated=sum(r["generated"] for r in records)))


def checkpoints(args, loader, device):
    jobs = JOBS[args.host][args.arm]
    if args.uniform_reply:
        parent, step = {1289: (1181, 16384), 1290: (1194, 32768)}[args.uniform_reply]
        job = parent if args.preflight else args.uniform_reply
        if job == 1181:
            net, identity = loader.load(job, device=device, uniform_parent=True)
        else:
            net, identity = loader.load(job, device=device)
        if (identity["job"] != job or identity["step"] != step
                or identity.get("reply_updates") != (None if args.preflight else 325)):
            raise ValueError("Wrong uniform checkpoint or update count")
        yield "parent" if args.preflight else "uniform", (net, identity)
        return
    if args.late_reply:
        # The parent exists before either child. Both live children are
        # restored only inside allocations dependent on their respective fits.
        if args.preflight:
            print("Checking 1194 parent only. Child validation runs at scoring.")
            selection = (("parent", 1194),)
        elif args.late_reply == "full":
            selection = (("parent", 1194), ("reply", 1283))
        else:
            selection = (("short", 1284),)
        for label, job in selection:
            net, identity = loader.load(job, device=device)
            updates = {"parent": None, "reply": 1033, "short": 325}[label]
            if (identity["step"] != 32768 or identity["job"] != job
                    or identity.get("reply_updates") != updates):
                raise ValueError("Wrong 1194 parent or adaptation step")
            yield label, (net, identity)
            del net
        return
    if args.short_reply:
        yield "short", loader.load(loader.SHORT_JOBS[args.arm], device=device)
        return
    if not args.compact_reply:
        for label, job in zip(("parent", "reply"), jobs, strict=True):
            yield label, loader.load(job, device=device)
        return
    if args.everyday or not args.codec or not args.ggml:
        raise ValueError("Expected paired ARC codecs")
    net, identity = loader.load(jobs[1], device="cpu")
    compact, _, scorer, *_ = loader.sources()
    gg = scorer.pinned_module(args.codec, "compact_eval", compact.COMPACT)
    if args.host == "wrx80":
        gg.LIB = "8b7f59d14ec263a95a49db9bb5d3239bf62ea1d1e52550db5e67e62754451d71"
    codec = gg.ReferenceCodec(args.ggml)
    attention, ffn, table = compact.selected(net)
    master = table.detach().clone()
    if args.preflight:
        probe = torch.linspace(-1, 1, 512).reshape(1, 512)
        for kind in compact.KINDS:
            assert not torch.equal(probe, codec.roundtrip(probe, kind))
    else:
        compact.roundtrip(attention + ffn, codec, "q4_k")
        net.to(device).eval()
        net.head.weight = net.embed.weight
        _, _, table = compact.selected(net)
    for kind in compact.KINDS:
        if not args.preflight:
            with torch.no_grad():
                table.copy_(codec.roundtrip(master, kind))
        yield kind, (net, dict(identity, compact_body="q4_K", compact_tied=kind.replace("_k", "_K"),
                               ggml_library_zhash=gg.LIB, body_compact_bytes=33619968,
                               tied_compact_bytes=table.numel() // 256 * gg.BLOCK_BYTES[kind]))


CONTROL = {
    "haidass": "309ea760358c74e43daf25d7397455eccc6642da17985e8eec15e9ca01402579",
    "h12kv4": "ebdea3da126858efb65d94dfd4c8b19a02553ad54525f79571aa6c48a940090e",
}
WHY = "\nExplanation:"


def explain(lm, rows, saved, identity, preflight):
    """Reuse the raw option winner. Generate a separate keyed reason only on misses."""
    if saved["identity"] != identity:
        raise ValueError("Different control checkpoint")
    prompts, plan = [], []
    for row, record in zip(rows, saved["records"], strict=True):
        if (row["id"], row["key"]) != (record["id"], record["key"]):
            raise ValueError("Different validation item")
        lp = record["own"]["logp"]
        pick = lp.index(max(lp))
        hit = pick == row["key"]
        if hit != record["own_acc"] or len(lp) != len(row["choices"]):
            raise ValueError("Inconsistent control scores")
        indices = []
        for choice in (pick, row["key"]):
            prompt = row["prompt"] + " " + row["choices"][choice] + WHY
            if indices and prompt == prompts[indices[0]]:
                indices.append(indices[0])
            else:
                indices.append(len(prompts))
                prompts.append(prompt)
        plan.append(dict(id=row["id"], key=row["key"], pick=pick, hit=hit,
                         selected=indices[0], supplied=indices[1]))
    sizes = [len(lm.tok_encode(text)) for text in prompts]
    if max(sizes) >= 128 or len(plan) != 558:
        raise ValueError("Incomplete panel or no room for explanation")
    print(identity["job"], "unique reason requests", len(sizes), "longest prefix", max(sizes), flush=True)
    if preflight:
        return
    answers = lm.first_line(prompts, total=128, skip_blank_lines=True)
    for answer, size in zip(answers, sizes, strict=True):
        generated = len(answer["tokens"]) + int(answer["stop"] is not None)
        if size + generated > 128:
            raise ValueError("Explanation overflow")
        answer.update(prefix_ids=size, generated=generated)
    counts = dict(n=len(plan), correct=sum(r["hit"] for r in plan), requests=len(answers))
    for name in ("selected", "supplied"):
        items = [answers[r[name]] for r in plan]
        counts[name + "_generated"] = sum(x["generated"] for x in items)
        counts[name + "_capped"] = sum(x["reason"] == "cap" for x in items)
        counts[name + "_blank"] = sum(not x["text"].strip() for x in items)
    return dict(counts=counts, records=plan, explanations=answers)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", choices=JOBS, default="flux")
    p.add_argument("--arm", choices=JOBS["flux"], required=True)
    p.add_argument("--short-reply", action="store_true")
    adaptation = p.add_mutually_exclusive_group()
    adaptation.add_argument("--late-reply", choices=("full", "short"))
    adaptation.add_argument("--uniform-reply", type=int, choices=(1289, 1290))
    p.add_argument("--compact-reply", action="store_true")
    p.add_argument("--explain", action="store_true")
    p.add_argument("--control", type=Path)
    p.add_argument("--codec", type=Path)
    p.add_argument("--ggml", type=Path)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--arrow", type=Path)
    which.add_argument("--everyday", type=Path)
    for k in ("native", "tokenizer", "loader"):
        p.add_argument("--" + k, type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--output", type=Path)
    args = p.parse_args()
    if (args.late_reply or args.uniform_reply) and (
            args.host != "flux" or args.arm != "h12kv4" or not args.everyday
            or args.short_reply or args.compact_reply or args.explain):
        p.error("Late and uniform replies require the native Flux 12/4 Everyday comparison")
    if args.short_reply and (args.host != "flux" or not args.everyday or args.compact_reply or args.explain):
        p.error("Short reply scoring requires native Flux Everyday")
    native = module(args.native, "native_lm_eval")
    loader = module(args.loader, "lean_arc_loader")
    lm = reader(native, Tokenizer.from_str(checked(args.tokenizer, PYRA).decode()))
    if args.everyday:
        rows, requests = everyday(args.everyday, lm)
        for row in rows:
            row["tokens"] = [len(lm._encode_pair(row["prompt"], " " + choice)[1])
                             for choice in row["choices"]]
        meta = dict(split="Everyday", everyday=EVERYDAY, excluded=[273, 274], cap=40,
                    normalization="tokens", ties="strict")
    else:
        rows, requests = panel(args.arrow, lm)
        meta = dict(split="ARC-Easy validation", arrow=ARROW, excluded=EXCLUDE,
                    normalization="characters", ties="first")
    print(meta["split"], len(rows), "requests", len(requests), "max IDs",
          max(len(a) + len(b) for _, a, b in requests), flush=True)
    report = dict(host=args.host, arm=args.arm, tokenizer=PYRA,
                  context=128, batch=16, arms={}, **meta)
    if args.explain:
        if args.host != "flux" or args.everyday or args.compact_reply or not args.control:
            p.error("Expected native Flux ARC control")
        control = json.loads(checked(args.control, CONTROL[args.arm]))
        for key in ("arm", "arrow", "tokenizer", "context", "batch", "split", "excluded"):
            if control[key] != (list(EXCLUDE) if key == "excluded" else report[key]):
                raise ValueError("Different control " + key)
        report.update(control=CONTROL[args.arm], suffix=WHY, selection="raw-logp-first-max",
                      review_indices=[i * len(rows) // 32 for i in range(32)])
    if args.output:
        args.output.mkdir(exist_ok=False)
    device = "cpu" if args.preflight else "cuda:0"
    for label, (lm.model, identity) in checkpoints(args, loader, device):
        job = identity["job"]
        lm._device = torch.device(device)
        start = time.monotonic()
        if args.explain:
            result = explain(lm, rows, control["arms"][label], identity, args.preflight)
        if args.preflight:
            with torch.inference_mode():
                assert lm._logits([requests[0][1]]).shape[-1] == 16384
            print(job, "loaded", flush=True)
        elif not args.explain:
            scores = lm._loglikelihood_tokens(requests)
            policy = dict(cap=40) if args.everyday else dict(total=128, skip_blank_lines=True)
            replies = lm.first_line([r["prompt"] for r in rows], **policy)
            result = summarize(rows, scores, replies)
            if args.everyday:
                for form in ("plain", "example"):
                    subset = [r for r in result["records"] if r["form"] == form]
                    result["counts"].update({form + "_" + k: sum(r[k] for r in subset)
                                             for k in subset[0] if type(subset[0][k]) is bool})
        if not args.preflight:
            result.update(identity=identity, seconds=time.monotonic() - start)
            report["arms"][label] = result
            print(job, result["counts"], result["seconds"], flush=True)
        lm.model = None
    if args.output:
        name = "everyday.json" if args.everyday else "arc.json"
        (args.output / name).write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
# Tensor64 Training Lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.3
