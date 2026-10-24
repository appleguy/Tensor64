"""Vocabulary what-if for Tick: price the student vocabulary (SIM, EXTRAPOLATED).

No console capture exists at any vocabulary but 8,192, so every number here is
a counterfactual built on the validated g5l2 CDB3 calibration. Source facts
(benchmarks/n64/e2e_decoder_v1/e2e_core.c, dense tied head): the only
per-token work that depends on the vocabulary V is
  (a) the head stage: ONE RSP GEMV over the V x 512 INT4 embedding matrix, its
      CPU post-handling and the cache invalidate of the V outputs, and
  (b) the final 'epilogue' stage: a CPU loop over V logits (scale + argmax).
Everything else in the token program is independent of V. This module scales
exactly those pieces and nothing else; the frozen predictions and the
registry are untouched (capacity.run_dense takes the transform as opt-in).

Assumptions that are NOT measured (stated in every output row):
  * RSP head GEMV time is linear in output rows (rows*cols ratio, as the FFN
    widths already are in capacity.scale_dense_calibration).
  * Epilogue CPU loop time is linear in V (source loop, 4 rows per trip).
  * Head-stage CPU time after the GEMV is bracketed: 'fixed' (does not
    scale) to 'linear' (scales with V). The true value is between.
  * The V x 512 INT4 head is resident in RDRAM (the validated PI schedule
    streams only layer weights); not checked against the linker map.
"""
from __future__ import annotations
import csv
import json
from dataclasses import replace
from pathlib import Path

from .capacity import (VOCAB, HIDDEN, STRICT, STRETCH, ROM_CAP, dense_geometry,
                       run_dense)
from .freeze_pifast import PI_RATIO

V0 = VOCAB
RANK = 128                       # e2e_core.c is_v2 factorised head (head_a 128x512, head_b Vx128)
KNOWN_ESTIMATOR_UNDERESTIMATE = 8126704 - 7454880   # validated ROM 7bbe398a: strict-capture high-water minus manifest estimate
RESULTS = Path(__file__).resolve().parent / "results"


def int4_bytes(rows, cols):
    """INT4 codes plus one scale byte per 256 elements, as STUDENT_TOKENIZER_COST.json (8192x512 -> 2,113,536)."""
    return rows * cols // 2 + rows * cols // 256


def head_resident_bytes(vocab, head):
    if head == "dense":
        return int4_bytes(vocab, HIDDEN)
    if head == "factor128":
        return int4_bytes(RANK, HIDDEN) + int4_bytes(vocab, RANK)
    raise ValueError(head)


def rom_head_bytes(vocab, head):
    """Cartridge bytes for the embedding table plus head (dense head is the tied embedding)."""
    emb = int4_bytes(vocab, HIDDEN)
    return emb if head == "dense" else emb + head_resident_bytes(vocab, head)


def _tail_mask(program):
    """True for instructions after the last PASS_END of a token up to its TOKEN_END (norm/head/epilogue)."""
    mask = [False] * len(program)
    last_pass_end = None
    for i, ins in enumerate(program):
        if ins.kind == "TOKEN_BEG":
            last_pass_end = None
        elif ins.kind == "PASS_END":
            last_pass_end = i
        elif ins.kind == "TOKEN_END" and last_pass_end is not None:
            for j in range(last_pass_end + 1, i + 1):
                mask[j] = True
    return mask


def vocab_transform(vocab, head="dense", head_cpu="linear"):
    """Return a Calibration -> Calibration function scaling only the V-dependent token-tail work."""
    if vocab % 64:
        raise ValueError("vocab must be a multiple of 64 (INT4 GEMV row tiling)")
    if head_cpu not in ("fixed", "linear"):
        raise ValueError(head_cpu)
    ratio = vocab / V0
    rsp_ratio = ratio if head == "dense" else (RANK * HIDDEN + vocab * RANK) / (V0 * HIDDEN)

    def apply(cal):
        mask = _tail_mask(cal.program)
        rsp = dict(cal.rsp_ticks)
        out = []
        stage = None
        head_ids = []
        for i, ins in enumerate(cal.program):
            delay = ins.delay
            if mask[i]:
                if ins.kind == "STAGE_BEG":
                    stage = ins.detail
                if stage == "head" and ins.kind == "RSP_SUBMIT" and ins.arg >> 12 == 0:
                    head_ids.append(ins.arg)
                if stage == "head" and ins.detail == "invalidate" and ins.kind == "CACHE_END":
                    delay = round(delay * ratio)       # invalidate of V outputs: proportional to V
                if stage == "head" and ins.kind == "STAGE_END" and head_cpu == "linear":
                    delay = round(delay * (ratio if head == "dense" else rsp_ratio))
                if stage == "epilogue" and ins.kind == "STAGE_END" and ins.category == "stage_cpu":
                    delay = round(delay * ratio)       # logits loop over V
                if ins.kind == "STAGE_END":
                    stage = None
            out.append(replace(ins, delay=delay) if delay != ins.delay else ins)
        if not head_ids:
            raise ValueError("no head GEMV found in the token tail")
        for ident in head_ids:
            rsp[ident] = round(rsp[ident] * rsp_ratio)
        return replace(cal, program=out, rsp_ticks=rsp)

    return apply


def whatif_row(g, f, vocab, rate, head="dense", head_cpu="linear", case="p5_sd8_hold_steady"):
    base = run_dense(g, 2, f, rate, case)
    got = base if (vocab == V0 and head == "dense") else run_dense(
        g, 2, f, rate, case, transform=vocab_transform(vocab, head, head_cpu))
    geo = dense_geometry(g, 2, f)
    d_rdram = head_resident_bytes(vocab, head) - head_resident_bytes(V0, "dense")
    d_rom = rom_head_bytes(vocab, head) - rom_head_bytes(V0, "dense")
    rdram = geo["rdram_estimate_bytes"] + d_rdram
    rom = geo["sdram_estimate_bytes"] + d_rom
    return {
        "G": g, "R": 2, "F": f, "vocab": vocab, "head": head, "head_cpu_scaling": head_cpu,
        "PI": "fast" if rate != 1.0 else "ctrl", "case": case,
        "wall_ms_token": round(got["wall_ms"], 3),
        "delta_vs_8192_ms": round(got["wall_ms"] - base["wall_ms"], 3),
        "tok_per_s": round(1000 / got["wall_ms"], 4),
        "RSP_busy_ms": round(got["RSP_busy_ms"], 3), "CPU_work_ms": round(got["CPU_work_ms"], 3),
        "PI_busy_ms": round(got["PI_busy_ms"], 3), "binding_resource": got["binding_resource"],
        "rdram_estimate_bytes": rdram,
        "rdram_strict_fit": rdram <= STRICT, "rdram_stretch_fit": rdram <= STRETCH,
        "rdram_plus_known_underestimate_bytes": rdram + KNOWN_ESTIMATOR_UNDERESTIMATE,
        "rdram_stretch_fit_with_underestimate": rdram + KNOWN_ESTIMATOR_UNDERESTIMATE <= STRETCH,
        "rom_estimate_bytes": rom, "rom_fit": rom <= ROM_CAP,
        "evidence": ("SIM EXTRAPOLATED: calibrated at V=8192 only; head GEMV and logits loop scaled linearly in V"
                     if (vocab != V0 or head != "dense") else
                     "SIM, same as capacity.run_dense (V=8192 identity)"),
    }


def sweep(vocabs=(8192, 12288, 16384), shapes=((4, 1344), (5, 1344), (5, 1600), (6, 1344)),
          heads=("dense", "factor128"), cpu_modes=("fixed", "linear")):
    rows = []
    for g, f in shapes:
        for rate in (1.0, PI_RATIO):
            for v in vocabs:
                for head in heads:
                    for mode in cpu_modes:
                        if v == V0 and head == "dense" and mode != cpu_modes[0]:
                            continue            # identity row once
                        rows.append(whatif_row(g, f, v, rate, head, mode))
    return rows


def write(rows, stem="vocab_whatif_v1"):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"artifact_kind": "Tick vocabulary what-if, not frozen ROM predictions; no console capture at V != 8192",
               "calibration": "CDB3 g5l2 p5_sd8_hold_steady (capacity.run_dense)",
               "rows": len(rows), "known_estimator_underestimate_bytes": KNOWN_ESTIMATOR_UNDERESTIMATE}
    (RESULTS / f"{stem}_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    write(sweep())
