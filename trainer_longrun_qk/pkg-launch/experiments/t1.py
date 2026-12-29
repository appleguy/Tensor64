"""T1 full pretraining on decoded Compass documents with PyraLM's 16K tokenizer.

The checkpoint owns the next unread document ordinal and offset in each source.
No base weights, original token IDs, examples or lookahead buffers are persisted.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
import time
from types import ModuleType

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

ENGINE = "05367a9b33d7b11d573de7694b66abc797bdb1c529664215fba9c4afa5c8000f"
VARLEN = "d157a8fbbf6ad327117b5a06adf0ef9dd455d533b5f2fc8fc2129abbfe9d10bd"
PYRA = "1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711"
MANIFEST = "4a77eb0c4d31f6fca01a480942438484694db945be1e8afbe2f6978d508a604d"
SOURCE = Path("/srv/wNVM/t64/compass/mcore-c512-v1")
COMPASS = Path("/srv/wNVM/t64/quality-panel-20261222/tokenizer.json")
ROWS = {"fineweb": 58, "dclm": 48, "cosmopedia": 14, "finephrase": 8}
WIKI = Path("/srv/wNVM/t64/longrun-data-20261223/finish-facts")
WIKI_MANIFEST = "5ca6dd93e3fc1ae0861470246dfcde2a1a8fe5402875a7eefd553d5fb910e253"
WIKI_ROWS = {"fineweb": 51, "dclm": 42, "cosmopedia": 12, "finephrase": 7, "wiki": 16}
HOLD = 512
LENGTH = 2048
POSITIONS = np.arange(LENGTH, dtype=np.int32)
MICRO = 2
SEED = 20261227
RECIPE = dict(name="T1", study="t1.pretraining.base", seed=SEED, origin="random",
              source=MANIFEST, tokenizer=PYRA, vocab_size=16384, eos=1, bos=None, pad=0,
              engine=ENGINE, rows=ROWS, held_docs_reserved=HOLD,
              length=LENGTH, micro=MICRO, peak=8e-4, warmup=300, decay=4578, horizon=68240,
              precision="bf16", betas=[0.9, 0.95], weight_decay=0.1, clip=1.0, aux=0.01,
              pack="whole-doc-v1", parameters=371436288)
LAYER_RECIPE = dict(RECIPE, study="t1.pretraining.layer-aux",
                    aux_scope="mean-of-layers", aux_dtype="float32", fork_step=16)
PARENT_REVISION = "938294594a4764335d6ccc48e321fbde669f5164"
PARENT_SOURCE = "761e90c7738586013643c9ed0b53014cbd459ae4a793de750e5a3fd92587c33d"
STEP_17_BATCH = "b3bed82ed0a7907ef2928e316bdd2f602fc89d2746981f3c2ad0d3d3cc98e44f"


ARC32 = "ab4b021a68b44cefc1e5b8afe81dd9c0deb3fbad408fdb3bc7c6ac5f5befea30"
BRANCH_START, BRANCH_END = 8192, 10240
MIX_END = 12288
WIKI_EIGHT = dict(ROWS, fineweb=54, dclm=44, wiki=8)
DOSE_END = MIX_END + 512
DOSE_ARMS = ("dose8", "dose16")
SPAN_ARMS = {"span2048": LENGTH, "span128": 128}
TAPER_START, TAPER_END = 13312, 13824
TAPER_FLOOR = 8e-5
WIKI_EXTRA_START = 53000  # Disjoint tail of the same held-excluded permutation.


def lr(step, branch=None):
    """Approximate the long WSD curve. A short stage never changes the horizon."""
    if not 1 <= step <= RECIPE["horizon"]:
        raise ValueError(step)
    if branch == "taper2048":
        # The first and last applied updates are the two endpoints.
        if not TAPER_START < step <= TAPER_END:
            raise ValueError(step)
        remaining = (TAPER_END - step) / (TAPER_END - TAPER_START - 1)
        return TAPER_FLOOR + (RECIPE["peak"] - TAPER_FLOOR) * remaining
    if branch == "cool":
        if not BRANCH_START <= step <= BRANCH_END:
            raise ValueError(step)
        return RECIPE["peak"] * (BRANCH_END - step) / (BRANCH_END - BRANCH_START)
    tail = (RECIPE["horizon"] - step) / RECIPE["decay"]
    return RECIPE["peak"] * min(1., step / RECIPE["warmup"], tail)


def digest(raw):
    return subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]


def batch_digest(batch):
    # The contiguous CPU batch stays alive until the synchronous digest returns.
    return digest(memoryview(batch.numpy()).cast("B"))


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Changed input {path}")
    return raw


def engine(path):
    scope = {"__name__": "experiments.v6_throughput"}
    exec(compile(checked(path, ENGINE), "v6_throughput.py", "exec"), scope)
    return scope["build"]


def varlen_backend(path):
    """Use the packed implementation tested by the paired step-4097 replay."""
    backend = ModuleType("experiments.t1_varlen")
    exec(compile(checked(path, VARLEN), "t1_varlen.py", "exec"), backend.__dict__)
    backend.register()
    return backend


class Documents:
    """Megatron-Core IndexedDataset v1, one complete uint16 sequence per document."""

    def __init__(self, name, index):
        folder = WIKI if name == "wiki" else SOURCE
        idx, data = folder / (name + ".idx"), folder / (name + ".bin")
        with idx.open("rb") as f:
            magic, version, dtype, count, n = struct.unpack("<9sQBQQ", f.read(34))
        if (magic, version, dtype, count, n) != (b"MMIDIDX\0\0", 1, 8, index["documents"], index["documents"] + 1):
            raise ValueError(f"Wrong document index for {name}")
        self.length = np.memmap(idx, "<i4", "r", 34, (count,))
        self.address = np.memmap(idx, "<i8", "r", 34 + 4 * count, (count,))
        self.tokens = np.memmap(data, "<u2", "r")
        if len(self.tokens) != index["tokens"]:
            raise ValueError("Wrong size for " + name)
        self.order = np.random.default_rng(SEED + list(WIKI_ROWS).index(name)).permutation(count)

    def __getitem__(self, i):
        j = self.order[i]
        first = self.address[j] // 2
        tokens = self.tokens[first:first + self.length[j]]
        if len(tokens) < 3 or tokens[-1] or not tokens[:-1].min() or tokens.max() >= 2048:
            raise ValueError("Expected a complete Compass document")
        return tokens[:-1].tolist()


class Text:
    def __init__(self, path, *, wiki=False):
        data = json.loads(checked(SOURCE / "manifest.json", MANIFEST))
        self.compass = Tokenizer.from_str(checked(COMPASS, data["tokenizer_sha256"]).decode())
        self.pyra = Tokenizer.from_str(checked(path, PYRA).decode())
        if self.pyra.get_vocab_size() != 16384 or self.pyra.token_to_id("<|endoftext|>") != 1:
            raise ValueError("Wrong Pyra tokenizer")
        self.docs = {k: Documents(k, data["indices"][k]) for k in ROWS}
        if wiki:
            article_index = json.loads(checked(WIKI / "manifest-wiki.json", WIKI_MANIFEST))
            self.docs["wiki"] = Documents("wiki", article_index)

    def read(self, name, start, stop):
        docs = self.docs[name]
        bodies = self.compass.decode_batch([docs[i] for i in range(start, stop)], skip_special_tokens=False)
        ids = self.pyra.encode_batch(bodies, add_special_tokens=False)
        return [np.asarray(r.ids, dtype=np.int32) if "\ufffd" not in t else np.empty(0, np.int32)
                for r, t in zip(ids, bodies, strict=True)]


class Stream:
    """Advance only on consumption. Chunk boundaries never inject an end token."""
    def __init__(self, text, held=False, cursor=None, *, rows=ROWS, rank_stop=None):
        self.text, self.held, self.rows = text, held, rows
        self.rank_stop = rank_stop
        self.queue = {k: deque() for k in rows}
        self.cursor = {k: list(cursor[k]) if cursor else [0 if held else HOLD, 0, 0] for k in rows}

    def take(self, name, size):
        number, offset, skipped = self.cursor[name]
        limit = HOLD if self.held else len(self.text.docs[name].order)
        if self.rank_stop is not None:
            limit = min(limit, self.rank_stop)
        if not (0 if self.held else HOLD) <= number < limit:
            raise ValueError("Cursor outside unique source documents")
        buf = self.queue[name]
        out = np.empty((3, size), dtype=np.int32)
        at = 0
        while at < size:
            if not buf:
                if number >= limit:
                    raise ValueError("Exhausted fresh " + name)
                buf.extend(self.text.read(name, number, min(number + 32, limit)))
            doc = buf[0]
            if len(doc) < 2 or doc.min() < 8 or doc.max() >= 16384:
                if offset:
                    raise ValueError("Invalid saved position")
                number += 1
                skipped += 1
                buf.popleft()
                continue
            if not 0 <= offset < len(doc):
                raise ValueError("Invalid document offset")
            run = min(size - at, len(doc) - offset, LENGTH - at % LENGTH)
            stop = offset + run
            out[0, at:at + run] = doc[offset:stop]
            out[1, at:at + run - 1] = doc[offset + 1:stop]
            out[1, at + run - 1] = 1 if stop == len(doc) else doc[stop]
            out[2, at:at + run] = POSITIONS[:run]
            at += run
            offset = stop
            if offset == len(doc):
                number += 1
                offset = 0
                buf.popleft()
        self.cursor[name] = [number, offset, skipped]
        return out.reshape(3, -1, LENGTH)

    def batch(self, step):
        counts = {k: 8 for k in self.rows} if self.held else self.rows
        total = sum(counts.values())
        data = np.empty((3, total, LENGTH), dtype=np.int32)
        # Invert the old gather so each source writes directly to its final rows.
        # Held rows stay in source order. There is no joined or shuffled intermediate.
        dest = (np.arange(total) if self.held else
                np.random.default_rng(SEED + step).permutation(total).argsort())
        at = 0
        for name, count in counts.items():
            data[:, dest[at:at + count]] = self.take(name, count * LENGTH)
            at += count
        return torch.from_numpy(data), {k: list(v) for k, v in self.cursor.items()}


class WikiReplacement(Stream):
    """Advance the common stream and substitute four rows from each web source."""
    def __init__(self, text, cursor, parent_digest=None, *, wiki_stop=None):
        super().__init__(text, cursor=cursor)
        self.wiki = Stream(text, cursor=cursor, rows={"wiki": 8}, rank_stop=wiki_stop)
        self.parent_digest = parent_digest

    def batch(self, step):
        batch, cursor = super().batch(step)
        if self.parent_digest is not None:
            if batch_digest(batch) != self.parent_digest:
                raise RuntimeError("Mismatched Compass batch before Wiki substitution")
            self.parent_digest = None
        # Keep every unaffected row in its original microbatch, even after restart.
        dest = np.random.default_rng(SEED + step).permutation(sum(ROWS.values())).argsort()
        fw = ROWS["fineweb"]
        web = fw + ROWS["dclm"]
        slots = np.concatenate((dest[fw-4:fw], dest[web-4:web]))
        batch.numpy()[:, slots] = self.wiki.take("wiki", 8 * LENGTH)
        cursor["wiki"] = list(self.wiki.cursor["wiki"])
        return batch, cursor


class WikiDose(WikiReplacement):
    """Keep the parent's eight Wiki rows identical at every step in both arms."""
    def __init__(self, text, cursor, branch, parent_digest=None):
        super().__init__(text, cursor, wiki_stop=WIKI_EXTRA_START)
        if branch not in DOSE_ARMS:
            raise ValueError("Unknown Wiki dose")
        self.wiki8_digest = parent_digest
        self.extra = None
        if branch == "dose16":
            start = [WIKI_EXTRA_START, 0, 0] if parent_digest is not None else cursor["wiki_extra"]
            if start[0] < WIKI_EXTRA_START:
                raise ValueError("Extra Wiki cursor outside the reserved tail")
            self.extra = Stream(text, cursor={"wiki": start}, rows={"wiki": 8})

    def batch(self, step):
        batch, cursor = super().batch(step)
        if self.wiki8_digest is not None:
            if batch_digest(batch) != self.wiki8_digest:
                raise RuntimeError("Mismatched parent Wiki8 batch")
            self.wiki8_digest = None
        if self.extra is not None:
            dest = np.random.default_rng(SEED + step).permutation(sum(ROWS.values())).argsort()
            fw = ROWS["fineweb"]
            web = fw + ROWS["dclm"]
            slots = np.concatenate((dest[fw-8:fw-4], dest[web-8:web-4]))
            batch.numpy()[:, slots] = self.extra.take("wiki", 8 * LENGTH)
            cursor["wiki_extra"] = list(self.extra.cursor["wiki"])
        return batch, cursor


def metric_file(root, name, record):
    dest = root / name
    if dest.exists():
        prior = json.loads(dest.read_text())
        current = json.loads(json.dumps(record))
        if name == "config.json":
            # A resumed allocation has a new job id but the same run identity.
            prior.pop("job", None)
            current.pop("job", None)
        if prior == current:
            return
        raise FileExistsError(dest)
    partial = dest.with_suffix(".json.writing")
    partial.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    partial.rename(dest)


def forward(model, batch):
    x, y, pos = batch
    # Transformers recognizes the reset position IDs and blocks attention between documents.
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        out = model(x, position_ids=pos, output_router_logits=True, use_cache=False)
        ce = F.cross_entropy(out.logits.flatten(0, 1), y.flatten())
    return ce, out.aux_loss, out.router_logits


@torch.no_grad()
def evaluate(model, held, step, domains=ROWS):
    model.eval()
    losses = []
    counts = torch.zeros(len(model.model.layers), 24, dtype=torch.int64, device=held.device)
    for b in held.split(MICRO, dim=1):
        ce, _, routes = forward(model, b)
        losses.append(ce)
        route = torch.stack(routes).float().softmax(-1).topk(4, -1).indices.flatten(1)
        counts.scatter_add_(1, route, torch.ones_like(route))
    model.train()
    n = held[0].numel()
    if not (counts.sum(1) == n * 4).all():
        raise RuntimeError("Invalid top-4 routing count")
    by_domain = torch.stack(losses).reshape(len(domains), -1).mean(1)
    return dict(name="T1", step=step, targets=n, ce=by_domain.mean().item(),
                by_domain=dict(zip(domains, by_domain.tolist())), active=(counts > 0).sum().item(),
                min_routes=counts.min().item(), max_routes=counts.max().item(), routes=counts.tolist())


def measure_held(model, step, held, held_hash, wiki=None, wiki_hash=None, *, backend=None):
    """Always score both panels with the original SDPA path, including after resume."""
    if backend:
        model.set_attn_implementation("sdpa")
    result = evaluate(model, held, step)
    result["held_sha256"] = held_hash
    if wiki is not None:
        result["wiki"] = evaluate(model, wiki, step, ("wiki",))
        result["wiki"]["held_sha256"] = wiki_hash
    if backend:
        model.set_attn_implementation(backend.NAME)
    return result


def training_span(batch, branch):
    """Split each document fragment into nonoverlapping blocks only for the short arm."""
    if branch != "span128":
        return batch
    x, y, pos = batch
    return torch.stack((x, y, pos.remainder(SPAN_ARMS[branch])))


def prepare_batch(model, cpu, device, micro, backend):
    """Wrap only this update. Optimizer, held evaluation and saves use the base model."""
    inputs = cpu.to(device, dtype=torch.int64)
    if backend:
        model = backend.Packed(model, backend.layouts(cpu[2], inputs.device, micro))
    return model, inputs


def layer_balance(routes, *, compare=False):
    """Mean of Mixtral's per-layer losses over the same unpadded microbatch.

    Each of the four distinct selections contributes once. The selected fractions
    sum to four, while the probabilities use all 24 experts before selection.
    """
    probs = torch.stack(routes).float().softmax(-1)
    selected = probs.topk(4, dim=-1).indices
    fractions = torch.zeros_like(probs).scatter_(-1, selected, 1.).mean(dim=1)
    means = probs.mean(dim=1)
    experts = probs.size(-1)
    local = (fractions * means).sum(-1).mean() * experts
    # Diagnostic only. No gradient from the pooled control enters this step.
    pooled = None
    if compare:
        pooled = (fractions.mean(0) * means.detach().mean(0)).sum() * experts
    return local, pooled


def grouped_balance(routes, groups, layer_aux):
    """Retain exactly one balancing population per consecutive pair of rows."""
    from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func
    chunks = [r.chunk(groups, dim=0) for r in routes]
    terms = []
    for pair in zip(*chunks, strict=True):
        if layer_aux:
            terms.append(layer_balance(pair)[0])
        else:
            # Re-enter the same autocast context used by the installed objective.
            with torch.autocast(routes[0].device.type, dtype=torch.bfloat16):
                terms.append(load_balancing_loss_func(pair, num_experts=24, top_k=4))
    return torch.stack(terms).mean()


def backward_batch(model, batch, micro, layer_aux, compare=False):
    """Accumulate the CE and two-row balances without updating any state."""
    if micro not in (2, 4) or batch.size(1) % micro:
        raise ValueError("Physical batch must contain complete router groups")
    stats = torch.zeros(2, device=batch.device)
    pieces = batch.split(micro, dim=1)
    if compare:
        audit = torch.zeros(2, device=batch.device)
    for part in pieces:
        ce, aux, routes = forward(model, part)
        if micro != MICRO:
            aux = grouped_balance(routes, micro // MICRO, layer_aux)
        elif layer_aux:
            original = aux.detach()
            aux, pooled = layer_balance(routes, compare=compare)
            if compare:
                audit += torch.stack((original, pooled)) / len(pieces)
                layer_dtype = str(aux.dtype)
        ((ce + RECIPE["aux"] * aux) / len(pieces)).backward()
        stats += torch.stack((ce.detach(), aux.detach())) / len(pieces)
        del ce, aux, routes
    rec = {}
    if compare:
        rec.update(hf_pooled_aux=audit[0].item(), fp32_pooled_aux=audit[1].item(),
                   hf_aux_dtype=str(original.dtype), layer_aux_dtype=layer_dtype)
    return stats, rec


def train_step(model, opt, batch, step, *, layer_aux=False, micro=MICRO, branch=None):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = lr(step, branch)
    compare = layer_aux and step == LAYER_RECIPE["fork_step"] + 1 and micro == MICRO
    stats, rec = backward_batch(model, batch, micro, layer_aux, compare)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["clip"], error_if_nonfinite=True)
    opt.step()
    rec.update(step=step, lr=lr(step, branch), loss=stats[0].item(), aux=stats[1].item(), grad_norm=norm.item(),
               physical_micro=micro, targets=batch[0].numel(), targets_seen=step * batch[0].numel())
    return rec


def gradient_error(model, reference):
    """Compare every unscaled gradient without allocating a second full vector."""
    errors = []
    for p, saved in zip(model.parameters(), reference, strict=True):
        if p.grad is None or p.grad.shape != saved.shape:
            raise RuntimeError("Missing gradient in microbatch trial")
        baseline = saved.to(p.grad.device)
        errors.append(torch.stack(((baseline - p.grad).square().sum(), baseline.square().sum())))
    err, scale = torch.stack(errors).sum(0).tolist()
    return math.sqrt(err / scale) if scale > 0 else math.inf


def profile_micro(model, batch, layer_aux):
    """Time the same eight rows in both groupings, leaving RNG and weights intact."""
    result = dict(selected=2, physical_rows=[2, 4], router_group=2, rows=8,
                  device=torch.cuda.get_device_name(), trials={}, operator_counts={})
    data = batch[:, :8].to("cuda", dtype=torch.int64)
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    timings = {2: [], 4: []}
    stats, peaks = {}, {}
    reference = None
    try:
        # Alternate the trial order. The first pair warms the allocator and kernels.
        for micro in (2, 4, 4, 2, 2, 4, 4, 2):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            values, _ = backward_batch(model, data, micro, layer_aux)
            torch.cuda.synchronize()
            timings[micro].append(time.perf_counter() - begin)
            stats[micro] = values.tolist()
            peaks[micro] = torch.cuda.max_memory_allocated()
        for micro in (2, 4):
            ce, aux = stats[micro]
            result["trials"][str(micro)] = dict(ce=ce, aux=aux, seconds=timings[micro][1:],
                                                peak_allocated=peaks[micro])
        # Keep the untimed reference off-device during the second backward.
        reference = [p.grad.detach().cpu() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        backward_batch(model, data, 4, layer_aux)
        relative = gradient_error(model, reference)
        reference = None
        if not math.isfinite(relative) or not all(math.isfinite(x) for pair in stats.values() for x in pair):
            raise RuntimeError("Nonfinite microbatch comparison")
        result.update(relative_grad_l2=relative, ce_gap=abs(stats[4][0] - stats[2][0]),
                      aux_gap=abs(stats[4][1] - stats[2][1]))
        # BF16 reductions can change low bits. Use the original path on material drift.
        if (relative <= .02 and result["ce_gap"] <= .001 and result["aux_gap"] <= .002
                and median(timings[4][1:]) < median(timings[2][1:])):
            result["selected"] = 4
        # Dispatch evidence only. Profiler overhead stays out of the timings above.
        model.zero_grad(set_to_none=True)
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            backward_batch(model, data[:, :result["selected"]], result["selected"], layer_aux)
            torch.cuda.synchronize()
        for event in prof.key_averages():
            if any(k in event.key.lower() for k in
                   ("grouped", "scaled_dot_product", "efficient_attention", "flash_attention",
                    "memcpy", "streamsynchronize", "cutlass")):
                result["operator_counts"][event.key[:160]] = event.count
    except Exception as exc:
        # An optional timing probe must never prevent the normal update.
        result = dict(selected=2, fallback=type(exc).__name__, detail=str(exc)[:240])
    finally:
        reference = None
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return result


def checkpoint(root, step):
    return root / f"step-{step:06d}.pt"


def save(root, model, opt, step, cursor, held, first, next_digest, *, recipe=RECIPE, backend=None):
    dest = checkpoint(root, step)
    if dest.exists():
        raise FileExistsError(dest)
    partial = dest.with_suffix(".writing")
    state = dict(recipe=recipe, step=step, cursor=cursor, model=model.state_dict(),
                 optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                 first=first, held=held, next_digest=next_digest, revision=os.getenv("T1_REVISION"),
                 source_sha256=os.getenv("T1_SOURCE_SHA"), torch_version=str(torch.__version__))
    if backend:
        state.update(train_attention=backend.NAME, varlen_sha256=VARLEN)
    with partial.open("xb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    partial.rename(dest)


def restore(root, model, opt, step, *, recipe=RECIPE):
    state = torch.load(checkpoint(root, step), map_location="cpu", mmap=True, weights_only=True)
    if state["recipe"] != recipe or state["step"] != step:
        raise ValueError("T1 checkpoint recipe or position changed")
    if step == 16 and (state.get("revision") != PARENT_REVISION
                       or state.get("source_sha256") != PARENT_SOURCE
                       or state.get("torch_version") != str(torch.__version__)
                       or state.get("next_digest") != STEP_17_BATCH):
        raise ValueError("Expected the original T1 step 16 with its step 17 batch")
    model.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    if (model.lm_head.weight is not model.model.embed_tokens.weight
            or len(opt.state) != len(list(model.parameters()))
            or any(int(v["step"]) != step for v in opt.state.values())):
        raise RuntimeError("Incomplete optimizer or untied head")
    return state["cursor"], state["first"], state["held"], state["next_digest"]


def continuation_recipe(config, mix, start, fork):
    """Inherit the selected router. The original four held domains never change."""
    previous = config["recipe"]
    if fork and start != 256:
        raise ValueError("The source comparison starts at step 256")
    layer = previous.get("aux_scope") == "mean-of-layers"
    base = LAYER_RECIPE if layer else RECIPE
    recipe = dict(base, study=f"t1.pretraining.{mix}", source_mix=mix, wiki_manifest=WIKI_MANIFEST,
                  rows=WIKI_ROWS if mix == "wiki16" else ROWS, router="layer" if layer else "pooled")
    if previous != (base if fork else recipe):
        raise ValueError("Changed T1 parent or stream")
    return recipe, previous


def abnormal_loss(history, loss):
    """Flag jumps for reporting only. Do not change the training schedule."""
    if not math.isfinite(loss):
        return True
    return len(history) >= 8 and loss > median(history) * 1.25


def check_release(step, stop):
    """At an interior save only, let the managed launcher request a restart."""
    command = os.environ.get("T1_CHECK_RELEASE")
    if not command or step >= stop or step % 512:
        return False
    try:
        result = subprocess.run([command, str(step)], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"T1 release check at {step} failed ({type(exc).__name__}), continuing", flush=True)
        return False
    if result.returncode:
        print(f"T1 release check at {step} returned {result.returncode}, continuing", flush=True)
        return False
    return result.stdout == b"upgrade"


def branch_recipe(config, branch, start, stop, fork):
    """Both schedules inherit the same saved AdamW moments and next document."""
    if branch == "taper2048":
        if not fork or (start, stop) != (TAPER_START, TAPER_END):
            raise ValueError("Taper requires the full-span 13312 checkpoint and a separate root")
        source, _ = branch_recipe(config, "span2048", start, stop, False)
        return dict(source, study="t1.mix.taper2048", branch=branch, parent_branch="span2048",
                    schedule="linear", schedule_start=start, schedule_end=stop,
                    final_lr=TAPER_FLOOR), source
    if branch == "span2048" and not fork:
        # The original span trial bounds are part of the saved identity. lr()
        # already uses the global horizon, so continue without a schedule reset.
        if start < MIX_END + 512 or start % 512 or stop != start + 512:
            raise ValueError("Resume full-span Compass in aligned 512-step chunks")
        base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
        steady, _ = branch_recipe({"recipe": base}, "steady", BRANCH_START, BRANCH_END, True)
        control, _ = branch_recipe({"recipe": steady}, "control", BRANCH_END, MIX_END, True)
        expected, _ = branch_recipe({"recipe": control}, branch, MIX_END, MIX_END + 512, True)
        if config["recipe"] != expected:
            raise ValueError("Unexpected full-span Compass configuration")
        return expected, expected
    if branch in SPAN_ARMS:
        if not fork or (start, stop) != (MIX_END, MIX_END + 512):
            raise ValueError("Span comparison requires one 512-step fork from Compass at 12288")
        source, _ = branch_recipe(config, "control", MIX_END - 512, MIX_END, False)
        return dict(source, study=f"t1.mix.{branch}", branch=branch, parent_branch="control",
                    schedule_start=start, schedule_end=stop, train_span=SPAN_ARMS[branch]), source
    if branch in DOSE_ARMS:
        if not fork or (start, stop) != (MIX_END, DOSE_END):
            raise ValueError("Wiki dose requires one 512-step fork from Wiki8 at 12288")
        source, _ = branch_recipe(config, "wiki8", MIX_END - 512, MIX_END, False)
        recipe = dict(source, study=f"t1.mix.{branch}", branch=branch, parent_branch="wiki8",
                      schedule_start=start, schedule_end=stop, wiki_extra_start=WIKI_EXTRA_START)
        if branch == "dose16":
            recipe.update(rows=dict(ROWS, fineweb=50, dclm=40, wiki=16),
                          source_mix="wiki8+8", substitution="last-eight-per-web-split-wiki")
        return recipe, source
    if branch in ("control", "wiki8"):
        if not BRANCH_END <= start < stop <= MIX_END or fork != (start == BRANCH_END):
            raise ValueError("Invalid T1 mix interval")
        base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
        parent = config["recipe"].get("branch" if fork else "parent_branch")
        if parent not in ("steady", "cool"):
            raise ValueError("Unknown T1 mix parent")
        source, _ = branch_recipe({"recipe": base}, parent, BRANCH_START, BRANCH_END, True)
        # The paired mix experiment uses the same rate from either endpoint.
        # A cooled parent restarts at peak with its saved AdamW moments.
        recipe = dict(source, study=f"t1.mix.{branch}", branch=branch, schedule="constant",
                      schedule_start=BRANCH_END, schedule_end=MIX_END, parent_branch=parent)
        if branch == "wiki8":
            recipe.update(source_mix="wiki8", rows=WIKI_EIGHT, substitution="last-four-per-web-before-shuffle")
        if config["recipe"] != (source if fork else recipe):
            raise ValueError("Wrong T1 mix parent")
        return recipe, config["recipe"]
    if (branch not in ("steady", "cool") or not BRANCH_START <= start < stop <= BRANCH_END
            or fork != (start == BRANCH_START)):
        raise ValueError("Invalid T1 schedule interval")
    base, _ = continuation_recipe({"recipe": LAYER_RECIPE}, "compass", 256, True)
    recipe = dict(base, study=f"t1.compass.{branch}", branch=branch,
                  schedule_start=BRANCH_START, schedule_end=BRANCH_END,
                  schedule="linear-to-zero" if branch == "cool" else "constant")
    if config["recipe"] != (base if fork else recipe):
        raise ValueError("Wrong T1 schedule parent")
    return recipe, config["recipe"]


@torch.inference_mode()
def free_answers(model, tokenizer, rows, step, backend):
    """Match the batch-16 option-free first-line protocol without importing lm-eval."""
    model.set_attn_implementation("sdpa")
    model.eval()
    records = []
    try:
        for start in range(0, len(rows), 16):
            live = []
            for row in rows[start:start+16]:
                prompt = "Question: " + row["question"] + "\nAnswer:"
                prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
                if not 0 < len(prefix) < 128:
                    raise ValueError(row["id"])
                answer = dict(text="", tokens=[], stop=None, reason="cap")
                records.append(dict(id=row["id"], prompt_ids=prefix, answer=answer))
                live.append((list(prefix), answer))
            while live:
                ids = torch.zeros((len(live), max(len(x) for x, _ in live)),
                                  dtype=torch.long, device=model.device)
                for i, (seq, _) in enumerate(live):
                    ids[i, :len(seq)] = torch.as_tensor(seq, device=model.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids, use_cache=False).logits
                choices = logits[range(len(live)), [len(x)-1 for x, _ in live]].argmax(-1).tolist()
                del logits
                pending = []
                for (seq, answer), token in zip(live, choices, strict=True):
                    if token == 1:
                        answer.update(stop=token, reason="eos")
                        continue
                    text = tokenizer.decode(answer["tokens"] + [token], skip_special_tokens=False)
                    lf = text.find("\n", len(text) - len(text.lstrip()))
                    answer["text"] = text if lf < 0 else text[:lf]
                    if lf >= 0:
                        answer.update(stop=token, reason="lf")
                        continue
                    answer["tokens"].append(token)
                    seq.append(token)
                    if len(seq) < 128:
                        pending.append((seq, answer))
                live = pending
    finally:
        model.train()
        model.set_attn_implementation(backend.NAME)
    for row in records:
        answer = row["answer"]
        row.update(generated=len(answer["tokens"]) + int(answer["stop"] is not None),
                   capped=answer["reason"] == "cap")
    counts = dict(n=len(records), generated=sum(r["generated"] for r in records),
                  capped=sum(r["capped"] for r in records),
                  blank=sum(not r["answer"]["text"].strip() for r in records))
    return dict(step=step, panel=ARC32, context=128, batch=16, records=records, counts=counts)


def needs_lookahead(step, stop, mix, branch):
    # A terminal dose has no successor. Exhaustion at 12801 must not lose its save.
    if step == stop and branch in DOSE_ARMS:
        return False
    return step < stop or stop == 16 or bool(mix and step < RECIPE["horizon"])


def run(args):
    root, start, stop = args.root, args.resume, args.until
    if not 0 <= start < stop <= RECIPE["horizon"]:
        raise ValueError("Invalid interval")
    parent, mix = args.parent_root, args.source_mix
    if (mix == "wiki8") != (args.branch == "wiki8" or args.branch in DOSE_ARMS):
        raise ValueError("Wiki replacement branches require --source-mix wiki8")
    if (args.profile_micro or args.micro_from) and not mix:
        raise ValueError("Only the overnight continuations may switch physical batch")
    if parent is not None and parent.resolve() == root.resolve():
        raise ValueError("Use --resume alone to continue in place")
    if mix:
        if args.layer_aux:
            raise ValueError("The selected checkpoint determines the balance loss")
        config = json.loads(((parent or root) / "config.json").read_text())
        if args.branch:
            recipe, previous = branch_recipe(config, args.branch, start, stop, parent is not None)
        else:
            recipe, previous = continuation_recipe(config, mix, start, parent is not None)
    else:
        recipe = LAYER_RECIPE if args.layer_aux else RECIPE
        previous = RECIPE if parent else recipe
        if parent and (not args.layer_aux or start != LAYER_RECIPE["fork_step"]):
            raise ValueError("Fork the layer comparison from step 16")
        if not parent and args.layer_aux and start <= LAYER_RECIPE["fork_step"]:
            raise ValueError("Layer comparison needs --parent-root for step 16")
    layer_aux = recipe.get("aux_scope") == "mean-of-layers"
    backend = varlen_backend(args.varlen) if args.varlen else None
    if args.branch:
        if not backend or mix not in ("compass", "wiki8") or not args.review:
            raise ValueError("T1 branches require packed Compass and the ARC32 panel")
        review = json.loads(checked(args.review, ARC32))
    if backend and (not start or (parent and not args.branch) or mix not in ("compass", "wiki8") or not layer_aux):
        raise ValueError("--varlen resumes the layer-balanced Compass training run in place")
    root.mkdir(parents=True, exist_ok=True)
    trace = root / f"steps-{start:06d}-{stop:06d}.jsonl"
    if args.recover:
        if not start or any(int(p.stem.split("-")[1]) > start for p in root.glob("step-*.pt")):
            raise ValueError("Recover from the latest saved checkpoint")
        interrupted = root / f"interrupted-{time.time_ns()}"
        interrupted.mkdir()
        reload_file = root / f"reload-{start:06d}.json"
        for p in (trace, reload_file, *root.glob("held-*.json"), *root.glob("*.writing")):
            if p.exists() and (p in (trace, reload_file) or p.suffix == ".writing"
                               or int(p.stem.split("-")[1]) > start):
                p.rename(interrupted / p.name)
    if trace.exists() or checkpoint(root, stop).exists():
        raise FileExistsError("This stage already has output")

    text = Text(args.tokenizer, wiki=bool(mix))
    held, held_end = Stream(text, held=True).batch(0)
    held_hash = batch_digest(held)
    held = held.to("cuda", dtype=torch.int64)
    wiki_config = {}
    wiki = wiki_hash = None
    if mix:
        wiki, wiki_end = Stream(text, held=True, rows={"wiki": 8}).batch(0)
        wiki_hash = batch_digest(wiki)
        wiki = wiki.to("cuda", dtype=torch.int64)
        wiki_config = dict(wiki_held_sha256=wiki_hash, wiki_held_end=wiki_end)

    build = engine(args.engine)
    torch.manual_seed(SEED)
    model = build(False, "cuda", vocab_size=16384, bos_token_id=None)
    model.config.pad_token_id = 0
    if sum(p.numel() for p in model.parameters()) != RECIPE["parameters"]:
        raise RuntimeError("Wrong T1 size")
    opt = torch.optim.AdamW(model.parameters(), lr=lr(1), betas=tuple(RECIPE["betas"]),
                            weight_decay=RECIPE["weight_decay"], fused=True)
    cursor, expected = None, None
    if start:
        cursor, first, before, expected = restore(parent or root, model, opt, start, recipe=previous)
        if backend and not expected:
            raise RuntimeError("Packed continuation requires the saved next-batch digest")
        if parent and mix in ("wiki16", "wiki8") and args.branch not in DOSE_ARMS:
            cursor["wiki"] = [HOLD, 0, 0]
    elif opt.state:
        raise RuntimeError("Expected empty AdamW state")
    if args.branch in DOSE_ARMS:
        stream = WikiDose(text, cursor, args.branch, expected)
    elif mix == "wiki8":
        stream = WikiReplacement(text, cursor, expected if parent else None)
    else:
        stream = Stream(text, cursor=cursor, rows=recipe["rows"])
    first_pair = None
    if not start or parent:
        lineage = {}
        if parent:
            source = json.loads((parent / "config.json").read_text())
            lineage = dict(parent=str(checkpoint(parent, start)), parent_revision=source["revision"],
                           parent_source_sha256=source["source_sha256"], first_batch=expected)
            if mix == "wiki8":
                first_pair = stream.batch(start + 1)
                lineage["parent_next_digest"] = expected
                expected = lineage["first_batch"] = batch_digest(first_pair[0])
        metric_file(root, "config.json", dict(recipe=recipe, model=model.config.to_dict(), **lineage,
                    source_sha256=os.getenv("T1_SOURCE_SHA"), revision=os.getenv("T1_REVISION"),
                    held_sha256=held_hash, held_end=held_end, runtime=str(torch.__version__),
                    device=torch.cuda.get_device_name(), job=os.getenv("SLURM_JOB_ID"), **wiki_config))

    def measure(step):
        return measure_held(model, step, held, held_hash, wiki, wiki_hash, backend=backend)

    history = deque(maxlen=32)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if first_pair is None:
            pending = pool.submit(stream.batch, start + 1)
        check = measure(start)
        if not start:
            first = check
            metric_file(root, "held-000000.json", check)
        else:
            for old, now in [(before, check)] + ([(before["wiki"], check["wiki"])] if "wiki" in before else []):
                if (old["held_sha256"] != now["held_sha256"] or old["routes"] != now["routes"]
                        or not math.isclose(old["ce"], now["ce"], abs_tol=2e-5)):
                    raise RuntimeError(f"T1 reload differed at step {start}")
            metric_file(root, f"reload-{start:06d}.json", check)
        print(f"T1 initial check step {start} CE {check['ce']:.6f}, active {check['active']}", flush=True)
        micro = MICRO
        if (root / "micro.json").exists():
            micro = json.loads((root / "micro.json").read_text())["selected"]
            if args.micro_from and json.loads(args.micro_from.read_text())["selected"] != micro:
                raise ValueError("The two continuations require the same grouping")
        elif args.branch:
            micro = json.loads((parent / "micro.json").read_text())["selected"]
            metric_file(root, "micro.json", dict(selected=micro, linked=str(parent / "micro.json")))
        elif args.profile_micro:
            preview, _ = pending.result()
            initial = batch_digest(preview)
            if expected and expected != initial:
                raise RuntimeError("Probe batch differs from checkpoint")
            expected = initial
            probe = profile_micro(model, preview, layer_aux)
            probe.update(batch_sha256=initial, start=start)
            metric_file(root, "micro.json", probe)
            micro = probe["selected"]
        elif args.micro_from:
            micro = json.loads(args.micro_from.read_text())["selected"]
            metric_file(root, "micro.json", dict(selected=micro, linked=str(args.micro_from)))
        if backend:
            if micro != backend.MICRO:
                raise ValueError("Packed replay used four physical rows")
            print(f"T1 training attention {backend.NAME} {VARLEN}, held sdpa", flush=True)
        print(f"T1 physical rows {micro}, router groups {MICRO}", flush=True)
        with trace.open("x") as f:
            for step in range(start + 1, stop + 1):
                begin = time.perf_counter()
                if first_pair is not None:
                    batch, cursor = first_pair
                    first_pair = None
                else:
                    batch, cursor = pending.result()
                signature = batch_digest(batch)
                if step == start + 1 and expected and signature != expected:
                    raise RuntimeError("Restored batch differs from saved next batch")
                lookahead = needs_lookahead(step, stop, mix, args.branch)
                if lookahead:
                    pending = pool.submit(stream.batch, step + 1)
                # Keep the saved stream digest independent of training-only boundaries.
                train_batch = training_span(batch, args.branch)
                net, inputs = prepare_batch(model, train_batch, "cuda", micro, backend)
                ready = time.perf_counter()
                rec = train_step(net, opt, inputs, step, layer_aux=layer_aux, micro=micro, branch=args.branch)
                if "train_span" in recipe:
                    rec["train_span"] = recipe["train_span"]
                if backend:
                    if net.used != len(net.plans):
                        raise RuntimeError("Unused packed attention layouts")
                    rec["train_attention"] = backend.NAME
                torch.cuda.synchronize()
                end = time.perf_counter()
                rec.update(seconds=end - begin, input_s=ready - begin, targets_s=rec["targets"] / (end - begin),
                           batch_sha256=signature, cursor=cursor, peak_allocated=torch.cuda.max_memory_allocated(),
                           peak_reserved=torch.cuda.max_memory_reserved(),
                           abnormal_loss=abnormal_loss(history, rec["loss"]))
                history.append(rec["loss"])
                line = json.dumps(rec, allow_nan=False)
                print(line, file=f, flush=True)
                print(line, flush=True)
                if step != stop and step % 256:
                    continue
                opt.zero_grad(set_to_none=True)
                now = measure(step)
                if step == stop or step % 512 == 0:
                    following = batch_digest(pending.result()[0]) if lookahead else None
                    save(root, model, opt, step, cursor, now, first, following, recipe=recipe, backend=backend)
                metric_file(root, f"held-{step:06d}.json", now)
                if args.branch:
                    answers = free_answers(model, text.pyra, review, step, backend)
                    metric_file(root, f"arc-{step:06d}.json", answers)
                    print("ARC32", step, answers["counts"], flush=True)
                print(f"T1 {step} CE {now['ce']:.6f}, active {now['active']}, "
                      f"held and save {time.perf_counter() - end:.2f}s", flush=True)
                if check_release(step, stop):
                    # Returning unwinds the trace and prefetch pool before the process exits.
                    print(f"T1 release available at checkpoint {step}, returning 75", flush=True)
                    return 75


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--branch", choices=("steady", "cool", "control", "wiki8", *DOSE_ARMS, *SPAN_ARMS, "taper2048"))
    parser.add_argument("--review", type=Path)
    parser.add_argument("--layer-aux", action="store_true")
    parser.add_argument("--parent-root", type=Path)
    parser.add_argument("--source-mix", choices=("compass", "wiki16", "wiki8"))
    parser.add_argument("--recover", action="store_true",
                        help="Move an interrupted attempt aside after its Slurm allocation ends")
    profile_args = parser.add_mutually_exclusive_group()
    profile_args.add_argument("--varlen", type=Path,
                              help="Pinned t1_varlen.py for training only, keeping SDPA for held scoring")
    profile_args.add_argument("--profile-micro", action="store_true")
    profile_args.add_argument("--micro-from", type=Path)
    raise SystemExit(run(parser.parse_args()))
