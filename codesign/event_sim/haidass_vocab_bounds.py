"""Exact greedy screening and PI geometry for a split Haidass W8 head.

The exhaustive W8 integer-head reference is scored separately from all
admissible selectors. Flux replay uses the original checkpoint in place.
"""
import argparse
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

from codesign.event_sim.pi_cuts import pi_cuts

PAGE = 131072
CAP = 65536
BAND = 128
WIDTH = 512
BASE = 39228000  # Held b39 donor's band-zero page phase.
SEED = 10 * BAND
MODES = ("two_pass", "anchor", "online_row", "online_band",
         "hindsight_upper", "oracle_winner")


def dot(weights, activation):
    return np.einsum("ij,j->i", weights, activation, dtype=np.int32, casting="safe")


def activation12(hidden):
    scale = np.max(np.abs(hidden)) / np.float32(2047)
    if scale == 0:
        return np.zeros(hidden.shape, np.int16), scale
    scaled = hidden / scale
    bias = np.where(scaled < 0, np.float32(-0.5), np.float32(0.5))
    return np.trunc(scaled + bias).clip(-2047, 2047).astype(np.int16), scale


def score(int_dot, coefficient):
    return np.asarray(int_dot, dtype=np.float32) * coefficient


def bounds(high, activation, coefficient, radix):
    coarse = dot(high, activation) * radix
    if coarse.shape != coefficient.shape:
        raise ValueError("scale shape")
    lo = (radix - 1) * activation[activation < 0].sum(dtype=np.int32)
    hi = (radix - 1) * activation[activation > 0].sum(dtype=np.int32)
    a, b = score(coarse + lo, coefficient), score(coarse + hi, coefficient)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite score endpoint")
    return coarse, np.minimum(a, b), np.maximum(a, b)


def better(score_, row, incumbent, incumbent_id, *, equal_self=False):
    comparison = np.less_equal if equal_self else np.less
    return ((score_ > incumbent) |
            ((score_ == incumbent) & comparison(row, incumbent_id)))


def admissible(lo, hi, refine, mode, band=BAND):
    """The refiner alone can see low codes. Its returned scores are exact."""
    rows = np.arange(len(lo))
    if mode in ("two_pass", "anchor"):
        anchor = int(lo.argmax())
        if mode == "two_pass":
            ids = rows[better(hi, rows, lo[anchor], anchor, equal_self=True)]
            return ids, refine(ids)
        value = refine(np.array([anchor]))
        rest = rows[(rows != anchor) & better(hi, rows, value[0], anchor)]
        ids = np.sort(np.r_[anchor, rest])
        values = np.empty(len(ids), np.float32)
        values[ids == anchor] = value[0]
        values[ids != anchor] = refine(rest)
        return ids, values
    if mode not in ("online_row", "online_band"):
        raise ValueError(mode)
    step = 1 if mode == "online_row" else band
    best, best_row = -np.inf, -1
    batches, values = [], []
    for first in range(0, len(lo), step):
        end = first + step
        ids = rows[first:end][better(hi[first:end], rows[first:end], best, best_row)]
        if not ids.size:
            continue
        exact = refine(ids)
        batches.append(ids)
        values.append(exact)
        j = int(exact.argmax())
        if better(exact[j], ids[j], best, best_row):
            best, best_row = exact[j], ids[j]
    return np.concatenate(batches), np.concatenate(values)


def runs(ids):
    if not len(ids):
        return []
    starts = np.r_[0, np.flatnonzero(np.diff(ids) != 1) + 1]
    return [[int(ids[start]), int(end - start)]
            for start, end in zip(starts, np.r_[starts[1:], len(ids)])]


def geometry(ids, high_bits, rows, cluster=1, *, mode="two_pass", anchor=None, seed=0):
    """Independent coalescible PI ranges, preserving absolute page cuts."""
    if rows % BAND or BAND % cluster or seed % BAND:
        raise ValueError("band geometry")
    coarse_band = BAND * (WIDTH * high_bits // 8 + 4)
    low_row = WIDTH * (8 - high_bits) // 8
    native_band = BAND*(WIDTH+4)
    coarse_base = BASE + seed//BAND*native_band
    low_base = coarse_base + (rows-seed)//BAND*coarse_band
    buckets = np.unique((ids-seed) // cluster) * cluster
    fetch = np.sort((buckets[:, None] + np.arange(cluster)).ravel())
    coarse = [cut for start in range(BASE, coarse_base, native_band)
              for cut in pi_cuts(start, native_band, PAGE)]
    coarse.extend(cut for start in range(coarse_base, low_base, coarse_band)
                  for cut in pi_cuts(start, coarse_band, PAGE, cap=CAP))
    def cuts(start, count, stride=None):
        return pi_cuts(low_base + start * low_row, count * low_row, PAGE, cap=CAP,
                       stride=stride, origin=low_base)

    fine = [cut for start, count in runs(fetch) for cut in cuts(start, count)]
    # Refinements already priced can't combine across decisions. The cluster
    # is fetched on first touch and retained through its remaining rows.
    if mode == "online_row":
        scheduled = sum(len(list(cuts(int(start), cluster))) for start in buckets)
    elif mode == "online_band":
        scheduled = sum(len(list(cuts(start, count, BAND*low_row))) for start, count in runs(fetch))
    elif mode == "anchor" and anchor >= seed:
        anchor_start = ((anchor-seed) // cluster) * cluster
        rest = fetch[(fetch < anchor_start) | (fetch >= anchor_start+cluster)]
        scheduled = len(list(cuts(anchor_start, cluster))) + sum(
            len(list(cuts(start, count))) for start, count in runs(rest))
    else:
        scheduled = len(fine)
    return dict(coarse_bytes=low_base-BASE, coarse_fragments=len(coarse),
                fine_bytes=len(fetch)*low_row, fine_fragments=len(fine),
                total_bytes=low_base-BASE+len(fetch)*low_row,
                total_fragments=len(coarse)+len(fine),
                causal_fine_fragments=scheduled, causal_total_fragments=len(coarse)+scheduled,
                individual_fine_fragments=sum(
                    len(list(pi_cuts(low_base+int(row-seed)*low_row, low_row, PAGE, cap=CAP)))
                    for row in ids),
                low_base=low_base)


def evaluate(weights, scales, activation, act_scale):
    if weights.shape != (len(scales), WIDTH) or activation.shape != (WIDTH,):
        raise ValueError("head geometry")
    if weights.dtype != np.int8 or activation.dtype != np.int16 or scales.dtype != np.float32:
        raise ValueError("expected int8 weights, int16 activations and binary32 scales")
    if np.min(activation) < -2047 or np.max(activation) > 2047:
        raise ValueError("activation outside A12")
    coefficient = scales * np.float32(act_scale)
    reference = score(dot(weights, activation), coefficient)
    winner = int(reference.argmax())
    result, seeded = {}, {}
    seed_size = min(SEED, len(weights))
    warm = score(dot(weights[:seed_size], activation), coefficient[:seed_size])
    for bits in (4, 5, 6):
        radix = 1 << (8-bits)
        high = weights // radix
        coarse, lo, hi = bounds(high, activation, coefficient, radix)
        if not ((lo <= reference) & (reference <= hi)).all():
            raise AssertionError("inadmissible interval")

        def refine(ids):
            low = np.bitwise_and(weights[ids], radix-1)
            return score(coarse[ids]+dot(low, activation), coefficient[ids])

        def refine_seeded(ids):
            exact = np.empty(len(ids), np.float32)
            prepaid = ids < seed_size
            exact[prepaid] = warm[ids[prepaid]]
            exact[~prepaid] = refine(ids[~prepaid])
            return exact

        all_rows = np.arange(len(reference))
        for seed, output, read in ((0,result,refine), (seed_size,seeded,refine_seeded)):
            lower, upper = lo.copy(), hi.copy()
            if seed:
                lower[:seed] = upper[:seed] = warm
            anchor = int(lower.argmax())
            policies = {}
            for mode in MODES:
                if mode == "hindsight_upper":
                    ids = all_rows[better(upper,all_rows,reference[winner],winner,equal_self=True)]
                    exact = read(ids)
                elif mode == "oracle_winner":
                    ids = np.array([winner])
                    exact = read(ids)
                else:
                    ids, exact = admissible(lower, upper, read, mode)
                if not np.array_equal(exact.view(np.uint32), reference[ids].view(np.uint32)):
                    raise AssertionError("refined score bits")
                if winner != int(ids[exact.argmax()]):
                    raise AssertionError("changed exact winner")
                suffix = ids[ids >= seed]
                policies[mode] = dict(rows=len(suffix), runs=runs(suffix),
                                      clusters={n: geometry(suffix,bits,len(reference),n,mode=mode,
                                                            anchor=anchor,seed=seed)
                                                for n in (1, 8, 32, 128)})
            output[bits] = policies
    return dict(winner=winner, score_bits=int(reference[winner].view(np.uint32)),
                split=result, seed_rows=seed_size, split_seeded=seeded)


def replay(root, tape, proxy):
    """Read four frozen prefixes. Run CPU body in fixed-token mode."""
    import torch
    import torch.nn.functional as F

    # Load publisher code directly in place, without transformers' dynamic
    # module copier. Use the existing evaluator's W4/W8 and KV8 helpers.
    package = ModuleType("haidass_pinned")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    from haidass_pinned.modeling_haidass import HaidassForCausalLM

    sys.path[:0] = [str(proxy), str(proxy.parent)]
    import evalw4
    import kv128
    import qat

    torch.set_num_threads(3)
    model = HaidassForCausalLM.from_pretrained(root, dtype=torch.float32,
                                              local_files_only=True).eval()
    table = model.get_input_embeddings().weight
    if table is not model.get_output_embeddings().weight or tuple(table.shape) != (36864, 512):
        raise ValueError("expected shared published table")
    data = {row["id"]: row for row in json.loads(tape.read_text())}
    results = []
    with torch.inference_mode():
        # This reproduces qat.fake_w8's binary16 round trip and reciprocal
        # multiply. The stored scales are the corresponding binary32 words.
        amax = table.detach().float().abs().amax(dim=-1, keepdim=True)
        scales = qat._f16(amax / qat.W8_MAX)
        scales = torch.where(scales == 0, torch.full_like(scales, qat.F16_MIN_NORMAL), scales)
        scales = torch.where(amax == 0, torch.ones_like(scales), scales)
        codes = torch.round(table.float() * scales.reciprocal()).clamp(-127,127).to(torch.int8)
        quantized = evalw4.quantize(model, "w8", None)
        if not torch.equal(table, codes.float() * scales):
            raise AssertionError("W8 row reconstruction differs from the scored proxy")
        kv128.install()
        for key, step in (("b01", 1), ("b01", 9), ("b39", 1), ("b39", 13)):
            row = data[key]
            prefix = row["prompt_ids"] + row["ids"][:step-1]
            if not 1 <= len(prefix) < 128:
                raise ValueError("frozen context")
            hidden, _ = model.model(torch.tensor([prefix]), use_cache=False)
            vector = hidden[0,-1].contiguous()
            fp_winner = int(F.linear(vector, table).argmax())
            act, act_scale = activation12(vector.numpy())
            scored = evaluate(codes.numpy(), scales[:,0].numpy(), act, act_scale)
            results.append(dict(id=key, step=step, live=len(prefix),
                                tape_winner=row["ids"][step-1], fp_winner=fp_winner,
                                act_scale_bits=int(act_scale.view(np.uint32)), **scored))
    return dict(checkpoint=root.name, tape=tape.as_posix(), quantization=quantized,
                baseline=dict(bytes=36864*(WIDTH+4),
                              band_page_fragments=sum(
                                  len(list(pi_cuts(BASE+b*BAND*(WIDTH+4), BAND*(WIDTH+4), PAGE)))
                                  for b in range(36864//BAND))),
                cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tape", required=True, type=Path)
    parser.add_argument("--proxy", required=True, type=Path)
    args = parser.parse_args()
    print("HAIDASS_BOUNDS_JSON=" + json.dumps(replay(args.checkpoint,args.tape,args.proxy)))
