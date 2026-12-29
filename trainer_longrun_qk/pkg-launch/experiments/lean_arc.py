"""Frozen ARC-Easy validation diagnostic. No test data, truncation or model updates."""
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
    return rows, requests


def summarize(rows, scores, answers):
    records = []
    pos = 0
    for row, gen in zip(rows, answers, strict=True):
        options = row["choices"]
        key = row["key"]
        rec = dict(id=row["id"], other=row["other"], key=key, answer=gen)
        for condition in ("own", "other"):
            lp = [x[0] for x in scores[pos:pos + len(options)]]
            pos += len(options)
            normalized = [x / len(t) for x, t in zip(lp, options, strict=True)]
            rec[condition] = dict(logp=lp, norm=normalized)
            for field, vals in (("acc", lp), ("acc_norm", normalized)):
                rec[condition + "_" + field] = vals.index(max(vals)) == key
                rec[condition + "_" + field + "_tie"] = vals.count(max(vals)) > 1
        text = gen["text"].strip().casefold()
        rec.update(exact=text == options[key].strip().casefold(), blank=not text,
                   capped=gen["reason"] == "cap", generated=len(gen["tokens"]) + int(gen["stop"] is not None))
        records.append(rec)
    if pos != len(scores):
        raise ValueError("Unpaired likelihoods")
    counts = {k: sum(r[k] for r in records) for k, v in records[0].items() if type(v) is bool}
    return dict(records=records, counts=dict(counts, n=len(rows), generated=sum(r["generated"] for r in records)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", choices=JOBS, default="flux")
    p.add_argument("--arm", choices=JOBS["flux"], required=True)
    for k in ("arrow", "native", "tokenizer", "loader"):
        p.add_argument("--" + k, type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--output", type=Path)
    args = p.parse_args()
    native = module(args.native, "native_lm_eval")
    loader = module(args.loader, "lean_arc_loader")
    lm = reader(native, Tokenizer.from_str(checked(args.tokenizer, PYRA).decode()))
    rows, requests = panel(args.arrow, lm)
    print("validation", len(rows), "requests", len(requests), "max IDs",
          max(len(a) + len(b) for _, a, b in requests), flush=True)
    report = dict(host=args.host, arm=args.arm, split="ARC-Easy validation", arrow=ARROW, tokenizer=PYRA,
                  excluded=EXCLUDE, context=128, batch=16, arms={})
    if args.output:
        args.output.mkdir(exist_ok=False)
    for label, job in zip(("parent", "reply"), JOBS[args.host][args.arm], strict=True):
        device = "cpu" if args.preflight else "cuda:0"
        lm.model, identity = loader.load(job, device=device)
        lm._device = torch.device(device)
        start = time.monotonic()
        if args.preflight:
            with torch.inference_mode():
                assert lm._logits([requests[0][1]]).shape[-1] == 16384
            print(job, "loaded", flush=True)
        else:
            scores = lm._loglikelihood_tokens(requests)
            replies = lm.first_line([r["prompt"] for r in rows], total=128, skip_blank_lines=True)
            result = summarize(rows, scores, replies)
            result.update(identity=identity, seconds=time.monotonic() - start)
            report["arms"][label] = result
            print(job, result["counts"], result["seconds"], flush=True)
        lm.model = None
    if args.output:
        (args.output / "arc.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
# Tensor64 Training Lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.3
