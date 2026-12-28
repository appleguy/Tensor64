"""Calibrate the four dense projections per Haidass layer on practice prompts.

The weight grid and evaluator come from the same numerical proxies as the
unmodified control. Supply the original 1,024 JSONL turns on FD 3. Calibration
sees the first 128 user prompts only, in order; the next eight prompts measure
local projection error. Neither set affects which model or score is reported.
"""

from collections import Counter
import json
import os
import subprocess
import time

import torch
from torch.nn import functional as F

TRAIN = "eea96ecdc9297e2a54b2b1fc73257f1b9079ae86b91c72a87874cf9c976f2a20"
REVISION = "860af548450cdbc4d5d7f90325a86b1dad95f53b"
N_CAL = 128
TARGETS = ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")


def input_ids(payload, tokenizer):
    sha = subprocess.run(["zhash", "-"], input=payload, check=True,
                         stdout=subprocess.PIPE).stdout.decode().split()[0]
    if sha != TRAIN:
        raise ValueError("Unexpected calibration source")
    ids = []
    for line in payload.splitlines()[:N_CAL + 8]:
        prompt = json.loads(line)["prompt"]
        if not prompt.startswith("Question: ") or not prompt.endswith("\nAnswer:"):
            raise ValueError("Unexpected practice framing")
        user = prompt.removeprefix("Question: ").removesuffix("\nAnswer:")
        text = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        ids.append(tokenizer(text, add_special_tokens=False).input_ids)
    if len(ids) != N_CAL + 8 or any(not 0 < len(x) <= 128 for x in ids):
        raise ValueError("Incomplete or over-budget prompts")
    return ids


def projections(model):
    return {f"model.layers.{i}.{name}": block.get_submodule(name)
            for i, block in enumerate(model.model.layers) for name in TARGETS}


@torch.no_grad()
def collect(model, layers, prompts, count=N_CAL):
    """Tap the publisher's direct F.linear operands. Exclude every pad row."""
    namespace = type(model.model.layers[0].self_attn).forward.__globals__
    direct = namespace["_lin"]
    names = {module: name for name, module in layers.items()}
    moments, check, tokens = {}, {}, Counter()
    device = next(model.parameters()).device

    def observe(x, layer):
        if layer in names:
            name = names[layer]
            flat = x.to(layer.weight.dtype)[valid].float()
            if calibration:
                tokens[name] += len(flat)
                if name not in moments:
                    moments[name] = flat.T @ flat
                else:
                    moments[name].addmm_(flat.T, flat)
            else:
                if name in check:
                    raise ValueError("Unexpected repeated projection")
                check[name] = flat
        return direct(x, layer)

    try:
        namespace["_lin"] = observe
        for part, calibration in ((prompts[:count], True), (prompts[count:], False)):
            for i in range(0, len(part), 8):
                batch = part[i:i + 8]
                width = max(map(len, batch))
                ids = torch.tensor([x + [36802] * (width - len(x)) for x in batch], device=device)
                valid = ids.ne(36802)
                model(input_ids=ids, attention_mask=valid.long(), use_cache=False, logits_to_keep=1)
    finally:
        namespace["_lin"] = direct
    expected = sum(map(len, prompts[:count]))
    if (set(moments) != set(layers) or set(check) != set(layers)
            or any(n != expected for n in tokens.values())):
        raise ValueError("Incomplete publisher activation coverage")
    return moments, check, expected


@torch.no_grad()
def quantize(model, tied, calib=None):
    import evalkv
    import qat
    from transformers import AutoTokenizer

    if tied != "w8" or calib is not None or model.training:
        raise ValueError("Expected a frozen model with W8 tables")
    tokenizer = AutoTokenizer.from_pretrained("DALabCommunity/Haidass-2.0-146M-Instruct",
                                              revision=REVISION, local_files_only=True,
                                              trust_remote_code=True)
    with os.fdopen(3, "rb") as stream:
        ids = input_ids(stream.read(), tokenizer)
    layers = projections(model)
    table, gram = model.get_input_embeddings().weight, model.model.ngram.table
    proj = model.model.ngram.proj
    if (len(layers) != 124 or table is not model.get_output_embeddings().weight
            or (table.numel(), gram.numel(), proj.numel()) != (18874368, 15000064, 32768)
            or sum(layer.weight.numel() for layer in layers.values()) != 111738880):
        raise ValueError("Unexpected model coverage")

    start = time.monotonic()
    moments, check, n = collect(model, layers, ids)
    exponents = Counter()
    errors = {name: [0., 0., 0.] for name in TARGETS}
    improved = 0
    for index, (name, layer) in enumerate(layers.items()):
        w = layer.weight
        h = moments.pop(name).cpu().double() / n
        if (h.shape != (w.size(1), w.size(1)) or not torch.isfinite(h).all()
                or h.diag().mean() <= 0):
            raise ValueError(f"Bad second moment for {name}")
        value, exponent = evalkv.weight.bounded.eval_module.gptq(w, h.numpy())
        exponents[int(exponent)] += 1
        x = check.pop(name)
        y = F.linear(x, w)
        peak = qat.fake_w4(w, allowed=None)
        baseline = (F.linear(x, peak) - y).square().sum().item()
        fitted = (F.linear(x, value) - y).square().sum().item()
        improved += int(fitted < baseline)
        dest = errors[name.split(".", 3)[3]]
        dest[0] += baseline
        dest[1] += fitted
        dest[2] += y.square().sum().item()
        w.copy_(value)
        if (index + 1) % 16 == 0:
            print(f"GPTQ {index+1}/124", flush=True)
    proj.copy_(qat.fake_w4(proj, allowed=None))
    table.copy_(qat.fake_w8(table))
    gram.copy_(qat.fake_w8(gram))
    evalkv.kv128.install()
    metrics = dict(method="activation-weighted W4 GPTQ, W8 tied and ngram tables, KV8",
                   source=TRAIN, docs=N_CAL, tokens=n, check_docs=len(ids) - N_CAL,
                   exponents=dict(exponents), projections_improved=improved,
                   squared_errors_peak_gptq_reference=errors, seconds=time.monotonic() - start)
    print(json.dumps(metrics), flush=True)
    return metrics


if __name__ == "__main__":
    import evalkv
    evaluator = evalkv.weight.bounded.eval_module
    evaluator.w4_weights = quantize
    evaluator.main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
