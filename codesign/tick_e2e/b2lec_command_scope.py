"""Re-fit retained b-2lec Count intervals by repeated command count and K-group work.

Read-only; this is a whole probe-window fit, not an exclusive RSP service price.
"""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re
from statistics import median

ORDER = (0, 1, 2, 2, 1, 0) * 2
COMMAND_COUNTS = (2, 4, 8, 16)
GROUPS = ((1, 2, 8), (1, 2, 8), (1, 2, 11))
TRIAL_MODE = (0, 1, 1, 0)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def rows(log, name):
    prefix = f"T64IRQ,{name},"
    for l in log.splitlines():
        if l.startswith(prefix):
            pairs = [s.split("=", 1) for s in l[len(prefix):].split(",")]
            fields = dict(pairs)
            need(len(fields) == len(pairs), f"duplicate {name} field")
            yield fields


def ring_crc(log, fmt):
    need(list(rows(log, "FORMAT")) == [{"format": str(fmt)}], "wrong format")
    need(list(rows(log, "DONE")) == [{"ok": "1"}], "missing/failed terminal record")
    ring = list(rows(log, "RING"))
    need(len(ring) == 20 and all(int(x["index"]) == i and x["visits"] == "2" and x["ok"] == "1"
                                 for i, x in enumerate(ring)), "bad ring coverage")
    pairs = [(x["output_crc"], x["output_crc_visit1"]) for x in ring]
    need(all(re.fullmatch(r"[0-9a-f]{8}", a) and a == b for a, b in pairs), "bad ring CRC pair")
    return pairs


def retained_samples(log):
    samples = defaultdict(list)
    crcs = {}
    for x in rows(log, "SAMPLE"):
        fx, n, g, trial, mode = (int(x[k]) for k in ("fixture", "tiles", "groups", "trial", "mode"))
        key = (fx, n, g, trial)
        need(key not in crcs and 0 <= fx < 3 and n in COMMAND_COUNTS and g in GROUPS[fx]
             and 0 <= trial < 4 and mode == TRIAL_MODE[trial], "bad sample incidence")
        crc = x["crc"]
        need(re.fullmatch(r"[0-9a-f]{8}", crc), "bad sample output CRC")
        crcs[key] = crc
        ticks = int(x["ticks"])
        start, end = int(x["start"]), int(x["end"])
        need(0 <= start < 2**32 and 0 <= end < 2**32 and 0 < ticks < 2**32
             and ticks == ((end - start) & 0xFFFFFFFF)
             and x["errors"] == "0", "bad sample elapsed ticks or output")
        samples[fx, mode, n, g].append(ticks)
    need(len(crcs) == 144, "incomplete sample capture")
    return {k: median(v) for k, v in samples.items()}, crcs


def fit(points):
    """Count = launch/drain intercept + c * commands + k * commands * groups."""
    n = len(points)
    xs, ws, ys = zip(*((c, c * g, y) for c, g, y in points))
    x, w, y = (sum(a) / n for a in (xs, ws, ys))
    xx, ww, xw, xy, wy = (sum((a - u) * (b - v) for a, b in zip(A, B))
                           for A, B, u, v in ((xs, xs, x, x), (ws, ws, w, w),
                                                 (xs, ws, x, w), (xs, ys, x, y),
                                                 (ws, ys, w, y)))
    det = xx * ww - xw * xw
    need(det > 0, "need at least two command counts and group counts")
    c, k = (xy * ww - wy * xw) / det, (wy * xx - xy * xw) / det
    return y - c * x - k * w, c, k


def scope(points):
    a, c, k = fit(points)
    # Train on 2/4/8 repeated commands; hold out all three 16-command cells.
    a0, c0, k0 = fit([p for p in points if p[0] < 16])
    holdout = [dict(groups=g, measured_ticks=y, predicted_ticks=round(a0 + n*c0 + n*g*k0, 3),
                    relative_error_pct=round(100 * (a0 + n*c0 + n*g*k0 - y) / y, 4))
               for n, g, y in points if n == 16]
    return dict(per_window_ticks=round(a, 3), per_command_ticks=round(c, 3),
                per_command_k_group_ticks=round(k, 3), n16_group_zero_intercept_ticks=round(a+16*c, 3),
                heldout_16=holdout)


def audit(working):
    read = lambda p: ((d := p.read_bytes()).decode(errors="replace"), hashlib.sha256(d).hexdigest())
    reference, sample_crc, reference_sha = {}, {}, {}
    for fmt in range(3):
        log, ref_sha = read(working / f"b2lec-prod-route/ares{fmt}.log")
        reference[fmt] = ring_crc(log, fmt)
        _, sample_crc[fmt] = retained_samples(log)
        reference_sha[str(fmt)] = ref_sha
    need(reference[0] == reference[1], "lossless reference is not bit-exact with raw")
    result = []
    for run, fmt in enumerate(ORDER):
        log, sha = read(working / f"b2lec-console/abba/run{run}/console_f{fmt}.log")
        need(ring_crc(log, fmt) == reference[fmt], "console ring CRCs disagree with Ares")
        cells, crc = retained_samples(log)
        need(crc == sample_crc[fmt], "console sample CRCs disagree with Ares")
        fits = {}
        for fx, mode in itertools.product(range(3), range(2)):
            fits[f"fx{fx}_mode{mode}"] = scope(
                [(n, g, cells[fx, mode, n, g]) for n, g in itertools.product(COMMAND_COUNTS, GROUPS[fx])])
        result.append(dict(run=run, format=fmt, sha256=sha, fits=fits))
    summary = {}
    for fmt in range(3):
        for key in result[0]["fits"]:
            matched = [r["fits"][key] for r in result if r["format"] == fmt]
            columns = ("per_window_ticks", "per_command_ticks", "per_command_k_group_ticks",
                       "n16_group_zero_intercept_ticks")
            errors = [h["relative_error_pct"] for x in matched for h in x["heldout_16"]]
            summary[f"format{fmt}_{key}"] = {
                **{k: round(median(x[k] for x in matched), 3) for k in columns},
                "heldout_16_rel_pct_range": [min(errors), max(errors)],
            }
    return dict(schema="b2lec-command-window-v1", ares_sha256=reference_sha,
                physical_runs=[{k: r[k] for k in ("run", "format", "sha256")} for r in result],
                samples_per_run=144, summary=summary,
                caveat="32-row repeated command; the log field tiles counts commands, not physical 8-row tiles")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private_working", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.private_working), indent=2))


if __name__ == "__main__":
    main()
