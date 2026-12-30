"""One answer-only pass on screened short English turns from a lean checkpoint."""
import argparse
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path
import random
import subprocess
import time
from types import ModuleType

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer


LEAN = "1ed32118b9609919ac32f73a338e3c21ea1f06da766ad4b285b71d3b755c9fbe"
LEAN_COOL = "87f74e5e09bbb157173d7bdaf2e4ab07b95dc5516ec9706a2780001739eb3208"
BATCH = 8
SEED = 181218
PEAK_LR = 0.00016
# Each schedule spends 12 visits per pass. The gradual pair moves one
# selection across the middle boundary while keeping the ends fixed.
PROFILES = {
    "early4": (4, 4, 2, 2), "late4": (2, 2, 4, 4),
    "p2334": (2, 3, 3, 4), "p4332": (4, 3, 3, 2),
}


def fd(n):
    return Path(f"/dev/fd/{n}")


def digest(data):
    return subprocess.check_output(["zhash", "-"], input=data).decode().split()[0]


def collate(turns, *, context=128):
    """Each (prompt, reply) includes EOS in the reply, never in the inputs."""
    width = max(len(p) + len(r) - 1 for p, r in turns)
    if width >= context:
        raise ValueError(f"Turn exceeds {context} positions")
    x = torch.zeros((len(turns), width), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (prompt, reply) in enumerate(turns):
        if (not prompt or len(reply) < 2 or reply[-1] != 1
                or any(not 2 <= t < 16384 for t in prompt + reply[:-1])):
            raise ValueError("Expected a complete Pyra turn")
        n = len(prompt) + len(reply) - 1
        x[i, :n] = torch.tensor(prompt + reply[:-1])
        y[i, len(prompt)-1:n] = torch.tensor(reply)
    return x, y


def batches(turns, *, context=128):
    # Similar lengths minimize padding in the unmasked router balance term.
    order = sorted(turns, key=lambda pair: len(pair[0]) + len(pair[1]))
    groups = [order[i:i+BATCH] for i in range(0, len(order), BATCH)]
    random.Random(SEED).shuffle(groups)
    return [collate(group, context=context) for group in groups]


def update(net, optimizer, x, y, step, count):
    warm = min(16, count)
    progress = max(0, step - warm) / max(1, count - warm)
    lr = PEAK_LR * min(1, step / warm) * (.55 + .45 * math.cos(math.pi * progress))
    optimizer.param_groups[0]["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits, aux, _ = net(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        total = loss + .01 * aux
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return torch.stack([loss.detach(), aux.detach(), norm])


def fit(net, train):
    net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=PEAK_LR, betas=(.9, .95),
                                  weight_decay=.1, fused=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    logs = []
    for step, (x, y) in enumerate(train, 1):
        logs.append(update(net, optimizer, x.cuda(), y.cuda(), step, len(train)))
        if step % 128 == 0 or step == len(train):
            print("step", step, logs[-1].tolist(), flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    net.eval()
    return optimizer, dict(seconds=elapsed, peak_allocated=torch.cuda.max_memory_allocated(),
                           step_ce_aux_norm=torch.stack(logs).tolist())


QA2 = "daed17fa507f2d51a5e22896d3a863991f2f6a45fecf63504115f0aa7c5bf4c4"
ASSOC = "32b9ddfd915dcf73cdfebb48812e4cc22239f2f5a2413cbd0d17769eeed2ca63"
SUPPLIED = "6645a7c96288c4ef1926860716c7dfaca76ab5b4c5b5bf1e3635ef5cf9cd93d1"


def encode_turn(tokenizer, prompt, reply):
    prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
    ids = tokenizer.encode(prompt + reply, add_special_tokens=False).ids
    if ids[:len(prefix)] != prefix:
        raise ValueError("Pyra token crosses answer boundary")
    return prefix, ids[len(prefix):] + [1]


def uniform_indices(size, count):
    """Sample complete turns once, preserving stream order within length ties."""
    return sorted(random.Random(SEED).sample(range(size), count))


def training_data(tokenizer, raw, short=False, uniform=False):
    if short and uniform:
        raise ValueError("Select one QA2 recipe")
    if digest(raw) != QA2:
        raise ValueError("Expected screened QA2 stream")
    turns = [encode_turn(tokenizer, **json.loads(line)) for line in raw.splitlines()]
    targets = sum(len(r) for p, r in turns)
    if (len(turns), targets) != (8261, 379141):
        raise ValueError("Unexpected turn or reply count")
    if short:
        turns = [(p, r) for p, r in turns if len(r) <= 24]
        targets = sum(len(r) for _, r in turns)
        if (len(turns), targets) != (2596, 34204):
            raise ValueError("Unexpected short QA2 subset")
    if uniform:
        indices = uniform_indices(len(turns), 2596)
        turns = [turns[i] for i in indices]
        targets = sum(len(r) for _, r in turns)
    train = batches(turns)
    recipe = dict(stream=QA2, turns=len(turns), targets=targets, updates=len(train),
                  batch_size=BATCH, seed=SEED, peak_lr=PEAK_LR, warmup=16,
                  schedule="cosine-to-10pct", optimizer="fresh-adamw", betas=[.9, .95],
                  weight_decay=.1, clip=1., balance=.01, context=128, passes=1,
                  labels="answer-and-eos", router_padding=sum(x.numel() for x, _ in train)
                  - sum(len(p) + len(r) - 1 for p, r in turns))
    if short:
        recipe["max_reply_including_eos"] = 24
    if uniform:
        recipe.update(selection="uniform-without-replacement", population=8261,
                      indices_sha256=digest(",".join(map(str, indices)).encode()),
                      short_overlap=sum(len(r) <= 24 for _, r in turns))
    return train, recipe


def bind_facts(scorer):
    import csv
    import io
    assoc = scorer.pinned_module(fd(13), "haidass_association", ASSOC)
    measure = assoc.module(fd(14), "fact_assignment", assoc.MEASURE)
    raw = assoc.checked(fd(15).read_bytes(), measure.FACTS_SHA)
    facts = list(csv.DictReader(io.StringIO(raw.decode(), newline=""), delimiter="\t"))
    lean = assoc.module(fd(16), "lean_association", SUPPLIED)

    class Reader(assoc.Reader):
        first_line = lean.first_line

    @torch.no_grad()
    def evaluate(net, tokenizer, arm, checkpoint, source):
        reader = Reader(net, tokenizer, False)
        bare = assoc.score(reader, measure, facts)
        row = dict(checkpoint=str(checkpoint), source_identity=source, bare=bare,
                   summary={"bare." + k: v for k, v in assoc.summarize(bare).items()})
        for kind in ("statement", "extract"):
            items, summary = lean.supplied(reader, assoc, measure, facts, extract=kind == "extract")
            row[kind] = items
            row["summary"].update({kind + "." + k: v for k, v in summary.items()})
        return dict(arms={arm: row}, pyra=assoc.PYRA, measure=assoc.MEASURE, facts=measure.FACTS_SHA,
                    pairs=len(measure.PAIRS), total_limit=128, precision="BF16, FP32 log-softmax")
    return evaluate


def write(path, report):
    with path.open("x") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False)


def parent_identity(lean, state, cfg, host, arm, report, reference, prior_result, checked, *, cool=False):
    if cool and (prior_result is None or (host, arm) != ("flux", "h12kv4")):
        raise ValueError("Cooldown requires a 32768 Flux 12/4 parent")
    if prior_result is None:
        return lean.continuation_identity(state, cfg, host, arm, report, reference)
    options = {"cool": True} if cool else {}
    return lean.late_identity(state, cfg, host, arm, report, reference,
                              prior_result.read_bytes(), checked, **options)


def install_profile(net, profile):
    widths = PROFILES[profile]
    for block, width in zip(net.core, widths, strict=True):
        block.top = width
    # The same physical blocks run in order on each of the two passes.
    return list(widths) * 2


@torch.no_grad()
def evaluate_profile(pilot, net, held, layer_fanout):
    """Use the pinned held loss and count actual dispatches on both passes."""
    net.eval()
    length = 128
    rows = 1024 // length
    x, y, reset = pilot.windows(held, length)
    loads = [[0] * len(block.experts) for _ in range(2) for block in net.core]
    visits = [0] * len(net.core)
    handles = []

    def begin(_module, _inputs, block_id):
        visits[block_id] += 1

    def count(_module, inputs, block_id, expert_id):
        layer = (visits[block_id] - 1) % 2 * len(net.core) + block_id
        loads[layer][expert_id] += inputs[0].shape[0]

    try:
        for i, block in enumerate(net.core):
            handles.append(block.register_forward_pre_hook(partial(begin, block_id=i)))
            for j, expert in enumerate(block.experts):
                handles.append(expert.register_forward_pre_hook(partial(count, block_id=i, expert_id=j)))
        if x.shape[0] % (rows * len(pilot.DOMAINS)):
            raise ValueError("Domain counts must align to whole evaluations")
        ce = [pilot.loss(net, batch)[0] for batch in
              zip(x.split(rows), y.split(rows), reset.split(rows), strict=True)]
    finally:
        for handle in handles:
            handle.remove()
        net.train()
    if any(sum(layer) != width * x.numel()
           for layer, width in zip(loads, layer_fanout, strict=True)):
        raise RuntimeError("Incomplete route counts")
    by_domain = torch.stack(ce).reshape(len(pilot.DOMAINS), -1).mean(1)
    return dict(context=length, targets=x.numel(), ce=by_domain.mean().item(),
                by_domain=dict(zip(pilot.DOMAINS, by_domain.tolist())), routes=loads,
                active=sum(n > 0 for layer in loads for n in layer),
                min_hits=min(map(min, loads)), max_hits=max(map(max, loads)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, choices=("flux", "wrx80"))
    parser.add_argument("--arm", required=True, choices=("haidass", "h12kv4"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prior-result", type=Path,
                        help="Use a 32768 checkpoint, checking its earlier 16384 result.json")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--fanout", type=int, choices=(2, 3),
                        help="Use this expert fanout for Flux 12/4 short QA2")
    parser.add_argument("--profile", choices=PROFILES,
                        help="Assign 12 expert visits across four shared blocks on each pass")
    parser.add_argument("--cool", action="store_true",
                        help="Require the Flux 12/4 parent cooled linearly to zero at 32768")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--short", action="store_true",
                      help="Keep naturally complete replies of at most 24 IDs including EOS")
    mode.add_argument("--uniform", action="store_true",
                      help="Sample 2596 complete turns without replacement at the short update budget")
    args = parser.parse_args()
    if args.profile is not None and args.fanout != 3:
        parser.error("--profile requires --fanout 3")
    if args.fanout is not None:
        if (args.host, args.arm) != ("flux", "h12kv4") or not args.short:
            parser.error("--fanout requires --short and Flux h12kv4")
        if args.prior_result is not None and (
            args.fanout != 3 or args.profile not in (None, "late4", "p2334") or args.cool
        ):
            parser.error("--fanout at step 32768 requires steady Flux h12kv4 with uniform three, late4 or p2334")
    if args.cool and (args.prior_result is None or (args.host, args.arm) != ("flux", "h12kv4")):
        parser.error("--cool requires Flux h12kv4 and --prior-result")
    if args.root.exists():
        parser.error("A separate unused child directory is required")
    raw = fd(10).read_bytes()
    if digest(raw) not in ((LEAN_COOL,) if args.cool else (LEAN, LEAN_COOL)):
        raise ValueError("Wrong lean checkpoint evaluator")
    lean = ModuleType("lean_broad64")
    exec(compile(raw, "lean_broad64.py", "exec"), lean.__dict__)
    original = (args.host, args.arm) == ("flux", "haidass")
    if original and args.prior_result is not None:
        parser.error("Flux Haidass reference is only available at 16384")
    if not original and (args.host, args.arm) not in lean.PARENTS:
        parser.error("No matched parent")
    scorer = lean.scorer_module(fd(3))
    base = scorer.pinned_module(fd(7), "t1_broad64_eval", scorer.BASE)
    ref = scorer.pinned_module(fd(4), "recurrent_moe", scorer.MODEL)
    pilot = scorer.pinned_module(fd(5), "recurrent_pilot", scorer.PILOT)
    tok = Tokenizer.from_str(base.checked(fd(11).read_bytes(), base.PYRA).decode())
    prompts = base.render(fd(9).read_bytes(), tok)
    reference = json.loads(base.checked(fd(6).read_bytes(), lean.CONTINUATION))["common"]
    held = torch.frombuffer(bytearray(base.checked(fd(8).read_bytes(), lean.HELD)),
                            dtype=torch.int32).reshape(3, 32, 2048)
    facts = bind_facts(scorer)
    train, recipe = training_data(tok, fd(12).read_bytes(), args.short, args.uniform)
    report = args.checkpoint.with_name("result.json").read_bytes()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    step = 32768 if args.prior_result is not None else 16384
    _, (cfg,) = lean.pair_layouts(ref, args.host, args.arm, step)
    if original:
        identity = scorer.checkpoint_identity(state, cfg, "off")
        if digest(report) != lean.CONTINUATION or identity != dict(reference, pkm=False):
            raise ValueError("Wrong 1135 Flux Haidass off parent")
    else:
        identity = parent_identity(lean, state, cfg, args.host, args.arm, json.loads(report),
                                   reference, args.prior_result, base.checked, cool=args.cool)
    if args.fanout is not None:
        cfg = replace(cfg, top=args.fanout)
        recipe["fanout"] = cfg.top
    with torch.device("meta" if args.preflight else "cpu"):
        net = scorer.model_for_scoring(ref, cfg, False)
    net.load_state_dict(state["model"], strict=True, assign=args.preflight)
    net.head.weight = net.embed.weight
    if args.profile is not None:
        recipe.update(profile=args.profile, layer_fanout=install_profile(net, args.profile))
    del state
    metadata = dict(host=args.host, arm=args.arm, parent=str(args.checkpoint),
                    parent_result=digest(report), parent_step=step, adaptation=recipe)
    if args.cool:
        metadata["parent_cooldown"] = identity["cooldown"]
    print(json.dumps(metadata), flush=True)
    if args.preflight:
        return

    args.root.mkdir()
    torch.manual_seed(SEED)
    net.cuda()
    net.head.weight = net.embed.weight
    optimizer, timing = fit(net, train)
    child = args.root / "reply.pt"
    torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                    parent_identity=identity, **metadata), child)
    del optimizer
    held_scores = (pilot.evaluate(net, held.cuda(), 128, cfg.top) if args.profile is None else
                   evaluate_profile(pilot, net, held.cuda(), recipe["layer_fanout"]))
    net.eval()
    write(args.root / "result.json", dict(**metadata, held=held_scores, **timing))
    start = time.monotonic()
    records = scorer.score(torch, base, net, tok, prompts, False, "cuda:0")
    checkpoint = dict(identity, step=step, path=str(child), arm="off" if original else args.arm,
                      reply_updates=len(train), parent_result=metadata["parent_result"])
    write(args.root / "broad64.json",
          dict(checkpoint=checkpoint, adaptation=recipe, panel_sha256=base.PROMPTS,
               tokenizer_sha256=base.PYRA, precision="bf16", generated=len(records),
               context=base.CONTEXT, policy="greedy-eos-or-lf-after-content",
               decode_seconds=time.monotonic() - start, records=records))
    scores = facts(net, tok, args.arm, child, digest((args.root / "result.json").read_bytes()))
    write(args.root / "transfer.json", dict(**scores, **metadata))


if __name__ == "__main__":
    main()
