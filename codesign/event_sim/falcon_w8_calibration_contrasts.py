"""Select extra real ordered Falcon calibration spans without accessing the holdout's observations."""
import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .audit_falcon_w8_transport_identifiability import PLAN_SHA, feature
from .falcon_w8_source_tick import entries
from .falcon_w8_stream_replay import classify_trace, slice_record

EXTRA_WINDOWS = (2, 3, 4, 5)
MAX_LOGICAL_READS = 5
MIN_COMMANDS, MAX_COMMANDS = 32, 240


def candidates(window):
    """Whole logical reads only, in original order, compact and timing-amortized."""
    groups = [tuple(rows) for _, rows in groupby(window, key=lambda c: c.read)]
    for lo in range(len(groups)):
        seq = ()
        for group in groups[lo:lo+MAX_LOGICAL_READS]:
            seq += group
            if len(seq) > MAX_COMMANDS:
                break
            if len(seq) >= MIN_COMMANDS:
                yield (len(seq), sum(c.sectors for c in seq)/16,
                       seq[-1].read-seq[0].read, sum(c.sectors < 16 for c in seq)), seq


def design_score(matrix):
    f = np.asarray(matrix, dtype=float)
    return float(np.linalg.svd(f/f[:,0,None], compute_uv=False)[-1])


def choose(cal, windows):
    matrix = [feature(part) for part in cal]
    answer = []
    used_geometry = set(matrix)
    for i in EXTRA_WINDOWS:
        # Only one slice per named calibration window. Deterministic ties use
        # the earliest exact sequence; duplicate feature vectors are forbidden.
        geometry = {}
        for x, seq in candidates(windows[i]):
            if x not in used_geometry:
                geometry.setdefault(x, seq)
        if not geometry:
            raise ValueError("no additional admissible contrast geometry")
        x, seq = max(geometry.items(), key=lambda f: round(design_score([*matrix, f[0]]), 12))
        matrix.append(x)
        used_geometry.add(x)
        answer.append(seq)
    if np.linalg.matrix_rank(np.asarray(matrix)) != len(matrix[0]):
        raise ValueError("additional slices do not identify the four-column design")
    return answer


def audit(bank, trace, raw_prior):
    if hashlib.sha256(raw_prior).hexdigest() != PLAN_SHA:
        raise ValueError("wrong original transport plan")
    original = json.loads(raw_prior)
    if hashlib.sha256(trace).hexdigest() != original["trace_sha256"]:
        raise ValueError("wrong ordered command trace")
    entries(bank)  # pinned bank structure and SHA
    windows = classify_trace(trace, len(bank))
    prior_slices = original["calibration_slices"]
    selected = choose(prior_slices, windows)
    added = [slice_record(bank, seq, f"contrast_{name}")
             for name, seq in zip(("two", "three", "four", "five"), selected, strict=True)]
    cal = [*prior_slices, *added]
    cal_lbas = {lba for r in cal for c in windows[r["window"]]
                if r["read_first"] <= c.read <= r["read_last"]
                for lba in range(c.lba, c.lba + c.sectors)}
    hold_lbas = {lba for c in windows[original["heldout_slice"]["window"]]
                 for lba in range(c.lba, c.lba + c.sectors)}
    return dict(original, scope="supplemental source-planned calibration; no card timing or authorization",
                original_plan_sha256=PLAN_SHA, calibration_slices=cal,
                calibration_holdout_lba_overlap_unique_sectors=len(cal_lbas & hold_lbas),
                contrast_design=dict(windows=list(EXTRA_WINDOWS), min_commands=MIN_COMMANDS,
                                     max_commands=MAX_COMMANDS, max_logical_reads=MAX_LOGICAL_READS,
                                     normalizer="per-command row", objective="greedy maximum minimum singular value",
                                     selected_without_holdout=True),
                cohort_note="Holdout record is unchanged; extra slices are distinct command occurrences, "
                            "not independent SD media content or decoder-interval samples.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("bank", "trace", "prior"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    print(json.dumps(audit(a.bank.read_bytes(), a.trace.read_bytes(), a.prior.read_bytes()),
                     indent=2, sort_keys=True))
