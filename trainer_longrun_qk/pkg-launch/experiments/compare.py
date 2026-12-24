"""Aggregate paired packed-window scores without loading a training backend."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import zipfile

import numpy as np

from experiments.score import BUCKETS, PANELS, WIDTHS
_FIELDS = {"meta", "nll", "targets", "window_sha", "bucket_nll", "bucket_targets"}
_ARM_PINS = ("arm", "run_id", "graph_sha", "ckpt_sha256", "binding_sha", "resolved_sha",
             "commit", "data_sha", "trainer_commit", "trainer_tag")
_PINS = ("run_id", "graph_sha", "ckpt_sha256", "set_sha256", "scorer", "binding_sha",
         "resolved_sha", "data_sha")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path, arm):
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        _require(len(archive.files) == len(_FIELDS) and set(archive.files) == _FIELDS,
                 "Unexpected score archive fields")
        arrays = {name: archive[name] for name in _FIELDS}
    meta = json.loads(arrays.pop("meta").item())
    _require(isinstance(meta, dict) and meta.get("arm") == arm, "Score arm does not match its label")
    width = meta.get("width")
    _require(type(width) is int and width in WIDTHS and meta.get("buckets") == list(BUCKETS),
             "Expected doc128, doc256 or doc512 with the standard position buckets")
    for field in _PINS:
        value = meta.get(field)
        _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
                 f"Invalid {field} in score metadata")
    for field in ("commit", "trainer_commit"):
        value = meta.get(field)
        _require(isinstance(value, str) and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value),
                 f"Invalid {field} in score metadata")
    tag = meta.get("trainer_tag")
    _require(isinstance(tag, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", tag),
             "Invalid trainer tag in score metadata")
    frozen_sha, frozen_rows, frozen_targets = PANELS[width]
    _require(meta["set_sha256"] == frozen_sha, "Panel hash differs from the frozen width pin")
    source = meta.get("source")
    _require(meta.get("engine") == "keras" and isinstance(meta.get("torch"), str)
             and meta.get("layout") == ["256", "64", "32"]
             and isinstance(source, dict) and bool(source)
             and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                     for value in source.values()), "Invalid scorer implementation metadata")

    progress = meta.get("progress")
    _require(isinstance(progress, list) and len(progress) == 4
             and all(type(value) is int and value >= 0 for value in progress),
             "Invalid checkpoint progress")
    cursor, step, live, supervised = progress
    _require(step > 0 and cursor == step * 64 and 0 < supervised <= live <= cursor * 512,
             "Checkpoint progress differs from the N1 training geometry")
    targets, nll = arrays["targets"], arrays["nll"]
    bucket_targets, bucket_nll = arrays["bucket_targets"], arrays["bucket_nll"]
    n = targets.size
    _require(n == frozen_rows, "Score row count differs from the frozen panel")
    for name, shape, dtype in (
        ("targets", (n,), "int64"), ("nll", (n,), "float64"),
        ("window_sha", (n,), "uint64"),
        ("bucket_targets", (n, len(BUCKETS) - 1), "int64"),
        ("bucket_nll", (n, len(BUCKETS) - 1), "float64"),
    ):
        arr = arrays[name]
        _require(arr.shape == shape and arr.dtype == np.dtype(dtype), f"Invalid {name} shape or dtype")
    _require(np.all((0 <= targets) & (targets <= width))
             and np.all((0 <= bucket_targets) & (bucket_targets <= width))
             and np.array_equal(bucket_targets.sum(axis=1), targets)
             and not np.any(bucket_targets[:, BUCKETS.index(width):]),
             "Invalid per-window or position-bucket target counts")
    _require(all(np.isfinite(arr).all() and np.all(arr >= 0) for arr in (nll, bucket_nll))
             and np.all(bucket_nll[bucket_targets == 0] == 0)
             and np.allclose(bucket_nll.sum(axis=1), nll, rtol=1e-12, atol=1e-12),
             "Invalid per-window or position-bucket NLL")
    total = int(targets.sum())
    _require(total == frozen_targets and type(meta.get("targets")) is int and total == meta["targets"],
             "Score target count differs from the frozen panel or score metadata")
    mean = float(nll.sum() / total)
    _require(type(meta.get("mean_nll")) in (int, float) and math.isfinite(mean)
             and math.isclose(mean, meta["mean_nll"], rel_tol=1e-12, abs_tol=1e-12),
             "Score metadata mean NLL differs from arrays")
    return meta, arrays, hashlib.sha256(raw).hexdigest(), mean


def _constant(values, message):
    first = values[0]
    _require(all(value == first for value in values), message)


def _pair(candidate, baseline):
    meta, arrays, _, _ = candidate
    base_meta, base_arrays, _, _ = baseline
    _require(meta["set_sha256"] == base_meta["set_sha256"], "Paired panel hashes differ")
    for key in ("window_sha", "targets", "bucket_targets"):
        _require(np.array_equal(arrays[key], base_arrays[key]), f"Paired {key} differs")
    # Delta-method standard error of the paired ratio of sums. A packed window
    # contributes one centered influence regardless of how many docs it holds.
    difference = arrays["nll"] - base_arrays["nll"]
    targets = arrays["targets"]
    delta = float(difference.sum() / targets.sum())
    se = None
    if targets.size > 1:
        influence = (difference - delta * targets) / targets.mean()
        se = float(influence.std(ddof=1) / math.sqrt(targets.size))
    _require(math.isfinite(delta) and (se is None or math.isfinite(se)), "Nonfinite paired result")
    return {"delta_nll": delta, "paired_window_cluster_se": se}


def _check_screens(baseline, scores, directories):
    """Check two ordinary-loss treatments against issued arms and train receipts."""
    from experiments.compass import verify_pair, _bytes
    from experiments.production import identity_of, read_marker
    from training.identity import check_arm

    pairs = {"ctrl@ce": "ctrl@clamp05", "ctrl@ratefixed": "ctrl@ratedecay",
             "ctrl@rate05fixed": "ctrl@rate05decay"}
    _require(baseline in pairs and set(scores) == {baseline, pairs[baseline]},
             "Expected ce vs clamp05 or ratefixed vs ratedecay at the same clamp, in that order")
    arms = dict(directories)
    _require(len(directories) == 2 and arms.keys() == scores.keys(),
             "Supply two distinct --screen-arm labels matching the scores")
    recipes, receipts = [], {}
    for label, location in arms.items():
        directory = Path(location).absolute()
        _require(directory.name == "ce" and len(directory.parents) >= 3, "Expected a CE arm")
        home = directory.parents[2]
        verify_pair(directory, home / "pkg")
        arm = check_arm(directory)
        resolved = arm["resolved"]
        name = resolved.get("screen", {}).get("name", "ce")
        _require(label == "ctrl@" + name and resolved["variant"] == "ce",
                 "Screen label does not match issued recipe")
        identity = identity_of(arm)
        receipt, receipts[label] = read_marker(home / "runs" / arm["run_id"], "train4096", identity)
        result = receipt["result"]
        expected = dict(identity, **arm["revision"], ckpt_sha256=result["export_sha256"],
                        progress=result["progress"], variant="ce")
        for meta, *_ in scores[label].values():
            _require(meta["progress"][1] == 4096 and all(meta.get(k) == v for k, v in expected.items()),
                     "Screen score differs from resolved arm or training receipt")
        # verify_pair checked each exact allowed setting. Everything else must match.
        recipe = {k: v for k, v in resolved.items() if k not in ("screen", "pair", "run_id")}
        recipe["env"] = dict(recipe["env"])
        if name == "clamp05":
            recipe["env"]["T64_ROUTE_CLAMP"] = "1.0"
        if name in ("ratedecay", "rate05decay"):
            for suffix in ("START", "END"):
                del recipe["env"]["T64_ROUTE_RATE_DECAY_" + suffix]
        recipes.append(_bytes(recipe))
    _constant(recipes, "Screen recipes differ outside the stated treatment")
    for width in WIDTHS:
        sizes = [by_width[width][0].get("micro") for by_width in scores.values()]
        _require(all(type(v) is int and v > 0 for v in sizes) and sizes[0] == sizes[1],
                 "Screen scoring microbatches differ or are missing")
    return receipts


def compare(baseline, panels, *, allow_partial=False, screen_arms=None):
    """Summarize (arm, score path) pairs at every supplied common width."""
    scores = {}
    digests = set()
    for label, path in panels:
        _require(isinstance(label, str) and re.fullmatch(
            r"[a-zA-Z][a-zA-Z0-9_-]{0,31}(?:@[a-zA-Z0-9][a-zA-Z0-9_-]{0,31})?", label),
            "Invalid arm label")
        arm = label.partition("@")[0]
        meta, arrays, digest, mean = _read(Path(path), arm)
        if meta.get("study") == "n1-compass":
            _require(meta.get("variant") in ("ce", "kd1") and arm == "ctrl"
                     and (screen_arms is not None or label in ("ctrl", "ctrl@" + meta["variant"])),
                     "Compass score label does not match resolved variant")
        else:
            _require("variant" not in meta and "study" not in meta,
                     "Unsupported study metadata")
        widths = scores.setdefault(label, {})
        _require(meta["width"] not in widths and digest not in digests, "Duplicate arm/width or score")
        widths[meta["width"]] = (meta, arrays, digest, mean)
        digests.add(digest)
    _require(baseline in scores, "No scores for the baseline arm")
    expected_widths = set(scores[baseline])
    _require(allow_partial or expected_widths == set(WIDTHS),
             "Supply doc128, doc256 and doc512 or explicitly use --allow-partial")
    _require(all(set(by_width) == expected_widths for by_width in scores.values()),
             "All arms must supply the same widths")

    all_meta = [score[0] for arm in scores.values() for score in arm.values()]
    common = ("progress", "scorer", "source", "engine", "torch", "layout", "data_sha")
    _constant([tuple(meta[field] for field in common) for meta in all_meta],
              "Scores mix checkpoint progress or scoring implementations")
    compass = [meta.get("study") == "n1-compass" for meta in all_meta]
    _require(all(compass) or not any(compass), "Cannot mix Compass and other study scores")
    if all(compass):
        _constant([meta["graph_sha"] for meta in all_meta], "Compass graphs differ")
    if screen_arms is not None:
        _require(all(compass) and not allow_partial, "Screens require three complete Compass panels")
        receipts = _check_screens(baseline, scores, screen_arms)
    elif all(compass):
        _require(len({meta["variant"] for meta in all_meta}) == len(scores),
                 "Repeated Compass variant requires explicit --screen-arm bindings")
    arm_pins = {}
    for label, by_width in scores.items():
        pin_fields = _ARM_PINS + (("study", "variant") if all(compass) else ())
        pins = [{key: meta[key] for key in pin_fields} for meta, *_ in by_width.values()]
        _constant(pins, "Scores for one arm mix run, graph or checkpoint identity or export pins")
        arm_pins[label] = pins[0]
    for key in ("run_id", "ckpt_sha256"):
        _require(len({pins[key] for pins in arm_pins.values()}) == len(arm_pins),
                 "Different comparison entries reuse a run or checkpoint identity")
    _require(len({s[0]["set_sha256"] for s in scores[baseline].values()}) == len(expected_widths),
             "Different widths reuse a panel hash")

    widths = {}
    for width in sorted(expected_widths):
        control = scores[baseline][width]
        entries = {}
        contrasts = {}
        for arm, by_width in sorted(scores.items()):
            score = by_width[width]
            pins = arm_pins[arm]
            entries[arm] = {"mean_nll": score[3], "score_sha256": score[2],
                            "arm": pins["arm"], "run_id": pins["run_id"],
                            "graph_sha256": pins["graph_sha"], "checkpoint_sha256": pins["ckpt_sha256"],
                            "binding_sha256": pins["binding_sha"], "resolved_sha256": pins["resolved_sha"],
                            "trainer_commit": pins["trainer_commit"], "trainer_tag": pins["trainer_tag"]}
            if all(compass):
                entries[arm].update(study=pins["study"], variant=pins["variant"])
            if screen_arms is not None:
                entries[arm].update(train_receipt_sha256=receipts[arm], micro=score[0]["micro"])
            if arm != baseline:
                contrasts[arm] = _pair(score, control)
        widths[f"doc{width}"] = {
            "panel_sha256": control[0]["set_sha256"], "windows": int(control[1]["targets"].size),
            "targets": control[0]["targets"], "arms": entries, "contrasts": contrasts,
        }
    return {"baseline": baseline, "progress": all_meta[0]["progress"],
            "scorer_sha256": all_meta[0]["scorer"], "panels": widths,
            "comparison": {
                "nll_unit": "nats per valid target",
                "delta": "candidate minus baseline",
                "pairing": "Ordered full-row hashes commit to windows, positions and masks. "
                           "Per-window and per-position-bucket target counts are checked directly.",
                "uncertainty": "Paired delta-method SE treats packed windows as clusters. "
                               "This is descriptive and does not establish independence of documents "
                               "or windows. Null means there were fewer than two windows.",
            }}


def _panel(text):
    arm, separator, path = text.partition("=")
    if not arm or not separator or not path:
        raise argparse.ArgumentTypeError("Provide --panel ARM=PATH or --panel ARM@RECIPE=PATH")
    return arm, Path(path)


def _write(path, result):
    body = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(body)
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--panel", type=_panel, action="append", required=True)
    parser.add_argument("--screen-arm", type=_panel, action="append",
                        help="Bind each ordinary-loss screen label to its issued CE directory")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Allow an explicitly matched subset of widths for a drill")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _require(args.out.resolve() not in {path.resolve() for _, path in args.panel},
                 "Output would replace a score input")
        _require(args.screen_arm is None or not os.path.lexists(args.out),
                 "Screen reports require a new output path")
        _write(args.out, compare(args.baseline, args.panel, allow_partial=args.allow_partial,
                                 screen_arms=args.screen_arm))
    except (OSError, EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
