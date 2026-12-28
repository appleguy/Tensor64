"""One in-memory Haidass Instruct attention update, then the existing PC evaluator.

Run with evalkv on PYTHONPATH. FD 3 is the original balanced practice JSONL.
Use the evaluator's --long /dev/fd/4 for held prompts. Only the evaluator reads
those prompts, after merge and rounding. No model or optimizer is written.
"""

import json
import math
import os
import subprocess
import time

import torch
from torch import nn
from torch.nn.utils import parametrize

CHECKPOINT = "DALabCommunity/Haidass-2.0-146M-Instruct"
REVISION = "860af548450cdbc4d5d7f90325a86b1dad95f53b"
TRAIN = "eea96ecdc9297e2a54b2b1fc73257f1b9079ae86b91c72a87874cf9c976f2a20"
PAD, END = 36802, 36801
BATCH, MICRO, LR, SEED = 8, 4, 0.0002, 181218


def encode_turn(row, tokenizer):
    prompt, reply = row["prompt"], row["reply"]
    if (not prompt.startswith("Question: ") or not prompt.endswith("\nAnswer:")
            or not reply.startswith(" ") or not reply.strip()):
        raise ValueError("Malformed training turn")
    text = prompt.removeprefix("Question: ").removesuffix("\nAnswer:")
    prefix = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    full = prefix + "Final answer:" + reply + "<|im_end|>"
    ids = tokenizer(full, add_special_tokens=False).input_ids
    before = tokenizer(prefix, add_special_tokens=False).input_ids
    if (ids[:len(before)] != before or len(ids) <= len(before) + 1 or len(ids) > 128
            or ids[-1] != END or END in ids[len(before):-1] or 0 in ids or PAD in ids
            or tokenizer.decode(ids, skip_special_tokens=False) != full):
        raise ValueError("Unexpected ChatML boundary or length")
    return ids, len(before)


def practice(payload, tokenizer):
    digest = subprocess.run(["zhash", "-"], input=payload, check=True,
                            stdout=subprocess.PIPE).stdout.decode().split()[0]
    if digest != TRAIN:
        raise ValueError("Wrong practice stream")
    rows = [json.loads(line) for line in payload.splitlines()]
    if (len(rows) != 1024 or len({r["prompt"] for r in rows}) != 1024
            or sum(r["reply"] == " Unknown" for r in rows) != 512):
        raise ValueError("Wrong turn balance")
    return [encode_turn(row, tokenizer) for row in rows]


def padded(turns, device):
    width = max(len(ids) for ids, _ in turns)
    x = torch.tensor([ids + [PAD] * (width - len(ids)) for ids, _ in turns], device=device)
    y = torch.tensor([[-100] * start + ids[start:] + [-100] * (width - len(ids))
                      for ids, start in turns], device=device)
    # Publisher forward shifts once. The first reply is predicted at start - 1.
    return dict(input_ids=x, attention_mask=x.ne(PAD).long(), labels=y, use_cache=False)


class AttentionDelta(nn.Module):
    """Haidass reads layer.weight directly, so adapt the weight even in F.linear."""

    def __init__(self, weight, rank=8, alpha=16):
        super().__init__()
        out, width = weight.shape
        self.a = nn.Parameter(weight.new_empty(rank, width))
        self.b = nn.Parameter(weight.new_zeros(out, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, weight):
        return weight + (self.b @ self.a) * self.scale


def attach(model):
    model.requires_grad_(False)
    layers = [proj for block in model.model.layers for proj in
              (block.self_attn.qkv_proj, block.self_attn.o_proj)]
    if len(layers) != 62 or any(
            proj.weight.shape != (1536 if i % 2 == 0 else 512, 512)
            or proj.weight.dtype != torch.float32 for i, proj in enumerate(layers)):
        raise ValueError("Unexpected attention projections")
    for layer in layers:
        parametrize.register_parametrization(layer, "weight", AttentionDelta(layer.weight))
    return layers


def step(model, optimizer, params, turns, device, micro=MICRO):
    optimizer.zero_grad(set_to_none=True)
    total = sum(len(ids) - n for ids, n in turns)
    loss_sum = 0.
    for i in range(0, len(turns), micro):
        part = turns[i:i + micro]
        count = sum(len(ids) - n for ids, n in part)
        with parametrize.cached():
            loss = model(**padded(part, device)).loss * (count / total)
        loss.backward()
        loss_sum += loss.detach()
    norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    return loss_sum.item(), norm.item()


def fit(model, turns):
    if len(turns) != 1024:
        raise ValueError("Expected 128 groups of eight")
    torch.manual_seed(SEED)
    started = time.monotonic()
    layers = attach(model)
    params = [p for p in model.parameters() if p.requires_grad]
    nparams = sum(p.numel() for p in params)
    if nparams != 761856:
        raise ValueError("Unexpected trainable parameter count")
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
    model.train()
    losses = []
    for i in range(0, len(turns), BATCH):
        loss, norm = step(model, optimizer, params, turns[i:i+BATCH], params[0].device)
        if not math.isfinite(loss) or (not i and not norm):
            raise ValueError("Invalid update")
        losses.append(loss)
        if i == 0 or len(losses) % 32 == 0:
            print(f"attention step={len(losses)} ce={loss:.5f} grad={norm:.5f}", flush=True)
    model.eval()
    for layer in layers:
        parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
    return dict(train_sha256=TRAIN, trainable=nparams, rank=8, alpha=16, lr=LR,
                seed=SEED, steps=len(losses), batch=BATCH, micro=MICRO,
                targets=sum(len(ids) - n for ids, n in turns),
                max_total=max(len(ids) for ids, _ in turns),
                first_16_ce=sum(losses[:16])/16, last_16_ce=sum(losses[-16:])/16,
                train_seconds=time.monotonic() - started,
                peak_allocated=torch.cuda.max_memory_allocated() if params[0].is_cuda else 0)


def main():
    from transformers import AutoTokenizer
    import evalkv

    def adapt(model, tied, calib=None):
        if tied != "w8" or calib is not None:
            raise ValueError("Expected W4 body, W8 table and no extra calibration")
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=REVISION,
                                                  local_files_only=True, trust_remote_code=True)
        with os.fdopen(3, "rb") as stream:
            turns = practice(stream.read(), tokenizer)
        stats = fit(model, turns)
        print("merged", json.dumps(stats), flush=True)
        quant = evalkv.weight.quantize(model, tied, calib)
        evalkv.kv128.install()
        return dict(quant, attention_update=stats)

    evaluator = evalkv.weight.bounded.eval_module
    evaluator.w4_weights = adapt
    evaluator.main()


if __name__ == "__main__":
    main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
