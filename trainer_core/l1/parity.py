"""Measured precision ladder for the L1 R1 export contract.

Runs the reference decoder in ``trainer_core.l1.decoder`` over the pilot tune
rows, first as the FP32 checkpoint (``float``) and then as each quantized
variant.  Every rung is measured against the same FP32 run on the same tokens:

* cross entropy over the masked target positions (float64 accumulation);
* top-1 target agreement;
* logit max-abs / RMS difference;
* free-route flips (expert set and order) against the FP32 proposals;
* the same variant with FP32 routes forced, which separates routing selection
  from the coefficient / gate arithmetic.

The JSON receipt is the evidence used by ``l1-export-parity-20261211.md``.
This is a CPU numpy reference: it is not console evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import decoder, export

LADDER = ("float", "fp16", "ideal_kv", "w4", "full")
ISOLATION = tuple(decoder.ISOLATION_VARIANTS)
ALL_VARIANTS = LADDER + ISOLATION


# ---------------------------------------------------------------------------
# checkpoint / data loading
# ---------------------------------------------------------------------------


def load_checkpoint(path: Path):
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "model" not in state:
        raise KeyError("checkpoint has no model state")
    return state


def load_rows(tune: Path, count: int):
    table = np.load(tune)
    if table.ndim != 3 or table.shape[1] < 5:
        raise ValueError(f"tune table shape {table.shape}")
    rows = []
    for index in range(min(count, len(table))):
        ids, targets, segment, pos, mask = table[index]
        rows.append({
            "ids": np.asarray(ids, dtype=np.int64),
            "targets": np.asarray(targets, dtype=np.int64),
            "segment": np.asarray(segment, dtype=np.int64),
            "pos": np.asarray(pos, dtype=np.int64),
            "mask": np.asarray(mask, dtype=bool),
        })
    return rows


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def cross_entropy(logits: np.ndarray, targets: np.ndarray):
    """Per-position CE in float64, before any mask or reduction."""
    value = logits.astype(np.float64)
    value = value - value.max(axis=-1, keepdims=True)
    logsum = np.log(np.exp(value).sum(axis=-1))
    return logsum - value[np.arange(len(targets)), targets]


def logit_distance(logits: np.ndarray, reference: np.ndarray, mask: np.ndarray):
    delta = (logits[mask] - reference[mask]).astype(np.float64)
    if not delta.size:
        return {"max_abs": 0.0, "rms": 0.0, "reference_max_abs": 0.0}
    return {
        "max_abs": float(np.abs(delta).max()),
        "rms": float(np.sqrt(np.mean(delta * delta))),
        "reference_max_abs": float(np.abs(reference[mask]).max()),
    }


def route_flips(routes: np.ndarray, reference: np.ndarray):
    """Fraction of token/site proposals whose expert set or order moved."""
    length = routes.shape[1]
    set_flips = 0
    order_flips = 0
    total = 0
    per_site = []
    for site in range(routes.shape[0]):
        moved = 0
        ordered = 0
        for token in range(length):
            left = routes[site, token]
            right = reference[site, token]
            if not np.array_equal(np.sort(left), np.sort(right)):
                moved += 1
            if not np.array_equal(left, right):
                ordered += 1
        set_flips += moved
        order_flips += ordered
        total += length
        per_site.append({"site": site, "set_flips": moved, "order_flips": ordered,
                         "tokens": length})
    return {
        "set_fraction": set_flips / total if total else 0.0,
        "order_fraction": order_flips / total if total else 0.0,
        "sites": per_site,
    }


def variant_metrics(decoder_, rows, reference, forced_routes=None):
    """Score one variant.  Flips always use the variant's *proposals*, i.e.
    what it would route to before any force override."""
    ce_sum = 0.0
    targets = 0
    target_hits = 0
    reference_hits = 0
    distance = {"max_abs": 0.0, "rms_sum": 0.0, "reference_max_abs": 0.0, "positions": 0}
    flips = None
    per_row = []
    began = time.time()
    for index, row in enumerate(rows):
        logits, _ = decoder_.run(
            row["ids"], pos=row["pos"], segment=row["segment"],
            forced=forced_routes[index] if forced_routes is not None else None)
        losses = cross_entropy(logits, row["targets"])
        count = int(row["mask"].sum())
        ce_sum += float(losses[row["mask"]].sum())
        prediction = logits.argmax(axis=-1)
        target_hits += int(((prediction == row["targets"]) & row["mask"]).sum())
        reference_prediction = reference["logits"][index].argmax(axis=-1)
        reference_hits += int(((prediction == reference_prediction) & row["mask"]).sum())
        delta = logit_distance(logits, reference["logits"][index], row["mask"])
        targets += count
        distance["max_abs"] = max(distance["max_abs"], delta["max_abs"])
        distance["reference_max_abs"] = max(distance["reference_max_abs"],
                                            delta["reference_max_abs"])
        distance["rms_sum"] += delta["rms"] ** 2 * count
        distance["positions"] += count
        proposals = np.stack([decoder_.proposed[site] for site in range(15)])
        row_flips = route_flips(proposals, reference["routes"][index])
        if flips is None:
            flips = row_flips
        else:
            flips["set_fraction"] += row_flips["set_fraction"]
            flips["order_fraction"] += row_flips["order_fraction"]
            for left, right in zip(flips["sites"], row_flips["sites"]):
                left["set_flips"] += right["set_flips"]
                left["order_flips"] += right["order_flips"]
                left["tokens"] += right["tokens"]
        per_row.append({
            "row": index,
            "ce": float(losses[row["mask"]].sum() / count) if count else None,
            "ce_sum": float(losses[row["mask"]].sum()),
            "positions": count,
            "accuracy": (int(((prediction == row["targets"]) & row["mask"]).sum())
                         / count if count else 0.0),
            "agreement": (int(((prediction == reference_prediction) & row["mask"]).sum())
                          / count if count else 0.0),
            "logit_max_abs": delta["max_abs"],
            "logit_rms": delta["rms"],
            "route_set_flips": row_flips["set_fraction"],
            "route_order_flips": row_flips["order_fraction"],
        })
    if flips is not None:
        flips["set_fraction"] /= len(rows)
        flips["order_fraction"] /= len(rows)
    return {
        "rows": len(rows),
        "positions": targets,
        "ce": ce_sum / targets if targets else None,
        "accuracy": target_hits / targets if targets else None,
        "agreement": reference_hits / targets if targets else None,
        "logit_max_abs": distance["max_abs"],
        "logit_rms": math.sqrt(distance["rms_sum"] / distance["positions"])
        if distance["positions"] else 0.0,
        "reference_max_abs": distance["reference_max_abs"],
        "routes_set_fraction": flips["set_fraction"] if flips else 0.0,
        "routes_order_fraction": flips["order_fraction"] if flips else 0.0,
        "route_sites": flips["sites"] if flips else [],
        "seconds": round(time.time() - began, 2),
        "per_row": per_row,
    }


def bootstrap_delta(variant, reference, draws=2000, seed=114977):
    """Paired row bootstrap over the masked CE, matching the pilot matrix."""
    if not draws:
        return None
    weights = np.array([row["positions"] for row in variant["per_row"]], dtype=np.float64)
    deltas = np.array([row["ce"] - ref["ce"] for row, ref in
                       zip(variant["per_row"], reference["per_row"])], dtype=np.float64)
    if not len(deltas):
        return None
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        pick = rng.integers(0, len(deltas), len(deltas))
        samples[index] = np.sum(deltas[pick] * weights[pick]) / np.sum(weights[pick])
    point = float(np.sum(deltas * weights) / np.sum(weights))
    return [point, float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def decode_rows(decoder_, rows):
    logits, routes = [], []
    for row in rows:
        out, selected = decoder_.run(row["ids"], pos=row["pos"], segment=row["segment"])
        logits.append(out)
        routes.append(selected)
    return {"logits": logits, "routes": routes}


# ---------------------------------------------------------------------------
# torch cross-check
# ---------------------------------------------------------------------------


def torch_reference(state, rows, refinement: int):
    import torch

    from .model import R1

    model = R1(refinement=refinement, gqa=True)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    model.eval()
    result = []
    with torch.no_grad():
        for row in rows:
            ids = torch.as_tensor(row["ids"])[None]
            segment = torch.as_tensor(row["segment"])[None]
            pos = torch.as_tensor(row["pos"])[None]
            logits, _ = model(ids, segment, pos)
            result.append(logits[0].float().numpy())
    return result, {"missing": list(missing), "unexpected": list(unexpected)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tune", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pack", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--variants", default=",".join(ALL_VARIANTS))
    parser.add_argument("--incremental-rows", type=int, default=0)
    parser.add_argument("--incremental-variants", default="float,full")
    parser.add_argument("--torch-reference-rows", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=0)
    parser.add_argument("--reuse-pack", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.checkpoint).parent.name
    started = time.time()

    state = load_checkpoint(Path(args.checkpoint))
    model = state["model"]
    refinement = int(state.get("identity", {}).get("refinement", 64))
    rows = load_rows(Path(args.tune), args.rows)

    pack_path = Path(args.pack) if args.pack else out / f"{tag}-pack.t64"
    if args.reuse_pack and pack_path.exists():
        manifest_path = pack_path.with_suffix(pack_path.suffix + ".json")
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    else:
        manifest = export.export_model(state, pack_path)
    pack = export.Pack(pack_path)
    weights = decoder.Weights(pack, model, refinement)

    receipt = {
        "schema": "t64-l1-parity-v1",
        "checkpoint": str(args.checkpoint),
        "tune": str(args.tune),
        "pack": str(pack_path),
        "pack_bytes": pack_path.stat().st_size,
        "pack_sha256": manifest.get("sha256"),
        "pack_exponents": manifest.get("exponent_histogram"),
        "refinement": refinement,
        "rows": len(rows),
        "context": int(len(rows[0]["ids"])) if rows else 0,
        "torch": state.get("identity", {}).get("torch", ""),
        "progress": state.get("progress"),
        "variants": {},
        "ladder_order": list(LADDER),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    reference = None
    for name in args.variants.split(","):
        name = name.strip()
        if not name:
            continue
        variant = decoder.BASE_VARIANTS.get(name) or decoder.ISOLATION_VARIANTS.get(name)
        if variant is None:
            raise KeyError(f"unknown variant {name}")
        try:
            engine = decoder.Decoder(weights, variant)
            if name == "float":
                reference = decode_rows(engine, rows)
                metrics = variant_metrics(engine, rows, reference)
                metrics["forced"] = None
            else:
                if reference is None:
                    raise RuntimeError("float must run before the other variants")
                metrics = variant_metrics(engine, rows, reference)
                metrics["forced"] = variant_metrics(engine, rows, reference,
                                                    forced_routes=reference["routes"])
            metrics["error"] = None
            receipt["variants"][name] = metrics
            print(f"{tag} {name}: ce={metrics['ce']} acc={metrics['accuracy']} "
                  f"agree={metrics['agreement']} max={metrics['logit_max_abs']} "
                  f"routes={metrics['routes_set_fraction']} {metrics['seconds']}s", flush=True)
        except Exception as error:  # keep the receipt even if one rung overflows
            receipt["variants"][name] = {"error": f"{type(error).__name__}: {error}"}
            print(f"{tag} {name}: ERROR {type(error).__name__}: {error}", flush=True)

    if args.bootstrap:
        base = receipt["variants"].get("float")
        if base and "per_row" in base:
            for name, metrics in receipt["variants"].items():
                if "per_row" in metrics:
                    metrics["ci"] = bootstrap_delta(metrics, base, args.bootstrap)
                forced = metrics.get("forced")
                if forced and "per_row" in forced:
                    forced["ci"] = bootstrap_delta(forced, base, args.bootstrap)

    if args.incremental_rows:
        receipt["incremental"] = {}
        names = [name.strip() for name in args.incremental_variants.split(",") if name.strip()]
        for name in names:
            variant = decoder.BASE_VARIANTS.get(name) or decoder.ISOLATION_VARIANTS[name]
            engine = decoder.Decoder(weights, variant)
            began = time.time()
            rows_out = []
            for index, row in enumerate(rows[:args.incremental_rows]):
                logits, routes = engine.run_incremental(row["ids"], pos=row["pos"],
                                                         segment=row["segment"])
                prefix_logits, prefix_routes = engine.run(row["ids"], pos=row["pos"],
                                                          segment=row["segment"])
                delta = np.abs(logits - prefix_logits)
                rows_out.append({
                    "row": index,
                    "logit_max_abs": float(delta.max()),
                    "logit_equal": bool(np.array_equal(logits, prefix_logits)),
                    "route_equal": bool(np.array_equal(routes, prefix_routes)),
                    "cache_bytes": int(getattr(engine, "last_cache_bytes", 0)),
                })
            receipt["incremental"][name] = {
                "rows": rows_out,
                "seconds": round(time.time() - began, 2),
            }
            print(f"{tag} incremental {name}: {rows_out}", flush=True)

    if args.torch_reference_rows:
        try:
            logits, load_info = torch_reference(state, rows[:args.torch_reference_rows],
                                                refinement)
            receipt["torch_reference"] = {"load": load_info, "rows": []}
            for index, value in enumerate(logits):
                row = rows[index]
                metrics = {key: value for key, value in
                           logit_distance(value, reference["logits"][index],
                                          row["mask"]).items()}
                losses = cross_entropy(value, row["targets"])
                count = int(row["mask"].sum())
                prediction = value.argmax(axis=-1)
                reference_prediction = reference["logits"][index].argmax(axis=-1)
                receipt["torch_reference"]["rows"].append({
                    "row": index, **metrics,
                    "ce": float(losses[row["mask"]].sum() / count) if count else None,
                    "accuracy": (int(((prediction == row["targets"]) & row["mask"]).sum())
                                 / count if count else 0.0),
                    "agreement": (int(((prediction == reference_prediction)
                                       & row["mask"]).sum()) / count if count else 0.0),
                })
            print(f"{tag} torch reference ok", flush=True)
        except Exception as error:
            receipt["torch_reference"] = {"error": f"{type(error).__name__}: {error}"}
            print(f"{tag} torch reference ERROR {error}", flush=True)

    receipt["seconds"] = round(time.time() - started, 1)
    destination = out / f"parity-{tag}.json"
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"wrote {destination}", flush=True)
    return receipt


if __name__ == "__main__":
    main()
