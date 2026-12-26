"""Read the 15 saved training-router EMA rows without running inference."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def summarize(ema, offsets, clamp, near_zero_fraction=0.01):
    """Use zero-based site and expert IDs and normalize each EMA row to unit mass."""
    if ema.ndim != 2 or ema.shape[0] != 15 or ema.shape[1] < 2 or ema.shape != offsets.shape:
        raise ValueError("expected matching (15, experts) route_ema and route_offset arrays")
    if not math.isfinite(clamp) or clamp <= 0:
        raise ValueError("offset clamp must be finite and positive")
    if not 0 < near_zero_fraction < 1:
        raise ValueError("near-zero fraction of uniform load must be between zero and one")
    experts = ema.shape[1]
    threshold = near_zero_fraction / experts
    tolerance = clamp * 1e-6
    visits = []
    for site, (load, offset) in enumerate(zip(ema.tolist(), offsets.tolist())):
        if any(not math.isfinite(x) or x < 0 for x in load) or not sum(load):
            raise ValueError(f"invalid EMA at site {site}")
        if any(not math.isfinite(x) or abs(x) > clamp + tolerance for x in offset):
            raise ValueError(f"invalid offset or wrong resolved clamp at site {site}")
        mass = math.fsum(load)
        shares = [x / mass for x in load]
        peak = max(shares)
        near_zero = [p for p in shares if p <= threshold]
        hits = [i for i, x in enumerate(offset) if abs(x) >= clamp - tolerance]
        visits.append(dict(
            site=site, pass_index=site // 5, bank_index=site % 5,
            peak_expert=shares.index(peak), peak_over_mean=peak * experts,
            effective_experts=math.exp(-math.fsum(p * math.log(p) for p in shares if p)),
            ema_mass=mass, near_zero_mass=math.fsum(near_zero),
            near_zero_expert_share=len(near_zero) / experts,
            offset_clamp_hits=len(hits), offset_clamped_experts=hits,
        ))
    worst = max(visits, key=lambda row: row["peak_over_mean"])
    return dict(
        schema=1, metric_kind="training_selection_ema",
        interpretation="Recent training load under router balancing. "
                       "Uniform load alone cannot establish specialization.",
        experts=experts, offset_clamp=clamp,
        offset_clamp_hits=sum(row["offset_clamp_hits"] for row in visits),
        near_zero_share_threshold=threshold,
        worst_site=worst["site"], worst_expert=worst["peak_expert"],
        worst_peak_over_mean=worst["peak_over_mean"], visits=visits,
    )


def load_buffers(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            return arrays["route_ema"], arrays["route_offset"]
    if path.suffix != ".pt":
        raise ValueError("expected a console .npz or training export model.pt")
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]
    return saved["route_ema"].numpy(), saved["route_offset"].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="existing console .npz or standalone model.pt")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--resolved", type=Path, help="the export's resolved training recipe")
    source.add_argument("--clamp", type=float, help="independently verified clamp for this export")
    parser.add_argument("--near-zero-fraction", type=float, default=0.01,
                        help="near-zero threshold as a fraction of uniform load (default: 0.01)")
    args = parser.parse_args()
    try:
        if args.resolved:
            recipe = json.loads(args.resolved.read_text())
            clamp = float(recipe["env"].get("T64_ROUTE_CLAMP", "0.1"))
        else:
            clamp = args.clamp
        report = summarize(*load_buffers(args.export), clamp, args.near_zero_fraction)
    except (ImportError, KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
