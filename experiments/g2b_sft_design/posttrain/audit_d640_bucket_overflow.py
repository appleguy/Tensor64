"""CPU/no-grad matched Q15 QAT probe: extend identical isolated rows to 512 or their length bucket."""
import argparse
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.g2b_sft_design import sft_open
from experiments.g2b_sft_design.posttrain.audit_d640_packed_prompt_context import digest
from experiments.g2b_sft_design.posttrain.fit_d640_prompt_replay import BUCKETS, HOLDOUT, SEQ
from experiments.g2b_sft_design.posttrain.plan_d640_prompt_replay import frames
from experiments.g2b_sft_design.templates import ASSISTANT, EOS, IGNORE, PAD, load_tokenizer
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def observed_overflow(idx, valid, labels, capacity, experts):
    """Count first-come top-1 drops by target mask, independent of expert outputs."""
    if idx.shape != (valid.numel(), 1) or labels.numel() != valid.numel():
        raise ValueError("expected matching flat tokens and single-route rows")
    routes = idx.flatten().tolist()
    live, lab = valid.flatten().tolist(), labels.flatten().tolist()
    occupancy = [0] * experts
    all_drops = label_drops = eos_drops = 0
    for e, keep, target in zip(routes, live, lab, strict=True):
        if not keep:
            if target != IGNORE:
                raise ValueError("a PAD input has a training label")
            continue
        if occupancy[e] >= capacity:
            all_drops += 1
            label_drops += target != IGNORE
            eos_drops += target == EOS
        occupancy[e] += 1
    return [all_drops, label_drops, eos_drops]


def select(docs, each=2):
    # Hash rank pins sampling without drawing a claim about typical pressure.
    ranked = {b: [] for b in BUCKETS}
    for doc in docs:
        prefix = doc["x"].index(ASSISTANT) + 1
        for f in frames(len(doc["x"]), prefix, SEQ, 32):
            b = BUCKETS[bisect_left(BUCKETS, len(f.coords))]
            if not any(doc["y"][i] != IGNORE for i in f.coords if i >= f.first_new):
                continue
            rank = hashlib.sha256(f"{doc['id']}|{f.first_new}".encode()).hexdigest()
            ranked[b].append((rank, doc, f))
    if any(len(rows) < each for rows in ranked.values()):
        raise ValueError("not enough supervised frames in a bucket")
    return {b: sorted(rows, key=lambda r: r[0])[:each] for b, rows in ranked.items()}


@torch.no_grad()
def probe(model, selected, extent, *, fixed_capacity=None, trace=None):
    def padded(x, pad):
        return x + [pad] * (extent - len(x))
    xs, ys = zip(*(f.materialize(doc) for _, doc, f in selected), strict=True)
    x = torch.tensor([padded(row, PAD) for row in xs])
    y = torch.tensor([padded(row, IGNORE) for row in ys])
    left_len = max(2, max(model.cfg.engram_v2["orders"]) - 1)
    left = torch.full((len(xs), left_len), PAD)
    valid = (x != PAD).flatten()
    nvalid = int(valid.sum())
    if nvalid != sum(map(len, xs)):
        raise ValueError("PAD token in original frame")
    counts, caps = [], []
    def capture(_module, args, kwargs):
        if not torch.equal(kwargs["valid"], valid):
            raise ValueError("expert dispatch mask disagrees with D640 input ABI")
        cap = args[3] if fixed_capacity is None else fixed_capacity
        caps.append(cap)
        counts.append(observed_overflow(args[1], valid, y, cap, model.cfg.num_experts))
        if trace is not None:
            trace.setdefault("routes", []).append(args[1][valid].clone())
        if fixed_capacity is not None:
            return (*args[:3], cap, *args[4:]), kwargs

    handles = [blk.experts.register_forward_pre_hook(capture, with_kwargs=True) for blk in model.blocks]
    try:
        logits, aux = model(x, left_ctx=left)
    finally:
        for h in handles:
            h.remove()
    total = sum(c[0] for c in counts)
    if abs(total / (nvalid * len(counts)) - float(model.last_stats["expert_drop_frac"])) > 1e-6:
        raise ValueError("counted dispatch overflow disagrees with actual model statistics")
    keep = y != IGNORE
    if trace is not None:
        trace.update(real_logits=logits.flatten(0, 1)[valid], label_logits=logits[keep])
    return dict(extent=extent, valid=nvalid, labels=int(keep.sum()), eos_labels=int((y == EOS).sum()),
                capacities=caps, drops_per_step_all_label_eos=counts, aux=float(aux),
                label_ce=float(F.cross_entropy(logits[keep].float(), y[keep])))


def compare_traces(a, b):
    if (len(a["routes"]) != len(b["routes"])
            or any(not torch.equal(x, y) for x, y in zip(a["routes"], b["routes"], strict=True))):
        raise ValueError("real-token routes changed under capacity-matched right padding")
    errors = {}
    for name in ("real_logits", "label_logits"):
        x, y = a[name], b[name]
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
        errors[name + "_max_abs_delta"] = float((x - y).abs().max())
        errors[name + "_exact"] = bool(torch.equal(x, y))
    return dict(real_token_routes_exact=True, **errors)


def dispatch_shapes(model, capacity, original_capacity):
    """Largest per-call tensor shapes, not summed peak, bandwidth or runtime."""
    cfg = model.cfg
    def elements(c):
        return dict(static_input_and_dummy=(cfg.num_experts*c + 1)*cfg.d_model,
                    gate_up=cfg.num_experts*c*2*cfg.expert_ffn_hidden,
                    static_output_and_dummy=(cfg.num_experts*c + 1)*cfg.d_model)
    return dict(capacity_matched=elements(capacity), extent_default=elements(original_capacity))


def load_model(checkpoint):
    ck = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    cfg = T64CSConfig(**ck["arch_config"])
    if (ck["qat_scale"] != "q15" or cfg.top_k != 1 or cfg.num_experts != 10 or not cfg.engram_v2
            or cfg.d_model != 640 or cfg.vocab_size != 8192 or cfg.moe_route_source != "prev_token_early"
            or any((cfg.train_loops_min, cfg.train_loops_mean, cfg.loops_train_range))):
        raise ValueError("expected the deterministic D640 8K Q15 probe geometry")
    cfg.mask_padding_in_routing = True
    cfg.routing_pad_id = PAD
    sft_open.validate_sft_pad_abi(cfg)
    apply_qat_bits(4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = T64CSHybrid(cfg)
    model.load_state_dict(ck["model_state_dict"], strict=True, assign=True)
    model.enable_qat(True)
    model.set_qat_scale("q15")
    model.moe_dispatch = "static"
    for blk in model.blocks:
        blk.experts.dispatch_mode = "static"
    model.train()
    return model, ck["step"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "records", "tokenizer"):
        p.add_argument(name, type=Path)
        p.add_argument("--" + name + "-sha", required=True)
    p.add_argument("--matched-capacity", action="store_true", help="hold capacity at the 512-row control value")
    a = p.parse_args()
    for name in ("checkpoint", "records", "tokenizer"):
        if digest(getattr(a, name)) != getattr(a, name + "_sha"):
            raise ValueError(f"{name} digest mismatched")
    torch.set_num_threads(4)
    model, step = load_model(a.checkpoint)
    cfg = model.cfg
    docs = sft_open.load_documents(a.records, load_tokenizer(a.tokenizer), objective="instruction")
    train, _ = sft_open.split(docs, HOLDOUT)
    results = {}
    for bucket, selected in select(train).items():
        base_trace, match_trace = ({}, {}) if a.matched_capacity else (None, None)
        fixed = probe(model, selected, SEQ, trace=base_trace)
        cap = fixed["capacities"][0]
        if a.matched_capacity and any(c != cap for c in fixed["capacities"]):
            raise ValueError("inconsistent control capacity")
        trial = probe(model, selected, bucket, fixed_capacity=cap if a.matched_capacity else None,
                      trace=match_trace)
        results[bucket] = {
            "frames": [{"sha256_of_id_and_start": rank, "length": len(f.coords),
                        "continuation": f.first_new > 0} for rank, _, f in selected],
            "fixed": fixed, "bucket": trial,
        }
        if a.matched_capacity:
            for key in ("valid", "labels", "eos_labels", "capacities", "drops_per_step_all_label_eos"):
                if fixed[key] != trial[key]:
                    raise ValueError(f"capacity-matched results disagree: {key}")
            if any(abs(fixed[key] - trial[key]) > 1e-6 for key in ("label_ce", "aux")):
                raise ValueError("capacity-matched CE or aux changed")
            default_c = math.ceil(cfg.capacity_factor * len(selected) * bucket / cfg.num_experts)
            results[bucket].update(compare_traces(base_trace, match_trace))
            results[bucket]["static_dispatch_tensor_elements"] = dispatch_shapes(model, cap, max(1, default_c))
    print(json.dumps(dict(
        scope="four deterministic two-row CPU no-grad matched batches, not an epoch estimate",
        checkpoint_sha256=a.checkpoint_sha, records_sha256=a.records_sha, tokenizer_sha256=a.tokenizer_sha,
        step=step, torch=torch.__version__, history=32, holdout_frac=HOLDOUT,
        trials=results, **({"capacity_policy": "match 512 rows using a CPU observation hook only"}
                           if a.matched_capacity else {}),
    ), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
