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

Console probes now ground the SCALING (ratios), not the absolute levels:
benchmarks/n64/vocab_head_probe (dense, 8K/12K/16K rows) and
benchmarks/n64/factorised_head_probe (rank-128, ROM af1a65418e1d, run_20261023_2128).
  * RSP head time is linear in MACs: factorised (head_a + head_b RSP time)/dense-8K measured
    0.2630/0.3856/0.5085 at 8K/12K/16K vs 0.2656/0.3906/0.5156 from the MAC ratio (model
    1.0-1.4% high, conservative); dense 16K = 1.999x.
  * Output unpack, logits loop and invalidate are linear in V rows and do NOT shrink
    when the head is factorised (unpack 8.34 vs 8.17 ms at 8K). Tick v1 scaled the head
    stage CPU time by the RSP MAC ratio for the factorised head; that contradicted the
    probe and is corrected here (v2).
  * The factorised path adds rank-128 requantisation, 0.141 ms (probe, uncached reads
    of 128 rows: an upper bound for the cached e2e path). The second RSP command's
    overhead was ~0 beyond the MAC-linear time.
A v2 probe run (6d8393d61bfc, run_20261023_2138) times the e2e read path itself (cached alias, hit-invalidate,
e2e unpack_dots, CRC-checked): 2.42 ms (8K dense) .. 4.89 ms (16K), invalidate 0.176 .. 0.351 ms; Tick's
e2e-trace head-stage CPU (2.50 ms at 8K) and invalidate (0.178 ms) agree within 4% (e2e_read_path_check).
Probe ABSOLUTE RSP levels do not transfer to the e2e decoder, so only ratios are used:
  * The probe reads the RSP output through UncachedAddr (1.0 us/row); e2e main.c
    reads the cached buffer after data_cache_hit_invalidate (Tick: 2.50 ms for 8,192
    rows, 0.31 us/row).
  * The probe issues one RSP command per 64-column group (dense 8K GEMV 40.49 ms);
    the e2e kernel issues one command for all groups (console median 31.58 ms).
Still NOT measured: any e2e capture at V != 8192; head output residency in RDRAM
(not checked against the linker map); model quality of the factorised head.
"""
from __future__ import annotations
import csv
import json
from dataclasses import replace
from pathlib import Path

from .capacity import (VOCAB, HIDDEN, STRICT, STRETCH, ROM_CAP, dense_geometry,
                       run_dense, calibrate, BROOT, BSESSIONS)
from .freeze_pifast import PI_RATIO

V0 = VOCAB
RANK = 128                       # e2e_core.c is_v2 factorised head (head_a 128x512, head_b Vx128)
TICKS_PER_MS = 46875
FACTOR_REQUANT_MS = 0.1409       # probe median, rank-128 requantisation between head_a and head_b
FACTOR_REQUANT_TICKS = round(FACTOR_REQUANT_MS * TICKS_PER_MS)
# factorised_head_probe medians (ms), Private working/factorised_head_probe/run_20261023_2128/fact_probe_summary.json
# (key: (mode, rows) -> a, requant, b, unpack, invalidate, epilogue). Used only to validate ratios.
PROBE_MS = {
    ("dense", 8192):       (0.0,    0.0,    40.4851, 8.1666, 0.1872, 3.2814),
    ("factorised", 8192):  (0.7030, 0.1409,  9.9430, 8.3416, 0.1872, 3.2815),
    ("factorised", 12288): (0.7026, 0.1385, 14.9096, 12.3127, 0.2745, 4.9213),
    ("factorised", 16384): (0.7024, 0.1412, 19.8819, 16.4540, 0.3619, 6.5604),
    ("dense", 16384):      (0.0,    0.0,    80.9348, 16.4572, 0.3619, 6.5608),
}
# Same ROM family, v2 build 6d8393d61bfc, run_20261023_2138: the e2e decoder's read path (cached alias, hit-invalidate,
# e2e unpack_dots; CRC identical to the uncached unpack in every block). key -> (invalidate ms, unpack ms) medians.
PROBE_E2E_READ_MS = {
    ("dense", 8192):       (0.1758, 2.4153),
    ("factorised", 8192):  (0.1758, 2.6393),
    ("factorised", 12288): (0.2632, 3.6650),
    ("factorised", 16384): (0.3505, 4.8829),
    ("dense", 16384):      (0.3506, 4.8865),
}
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


def probe_ratio_check():
    """Model scaling factors vs probe ratios (all relative to the probe's dense 8K row); SIM-vs-PHYSICAL ratio audit."""
    d_b, d_unp, d_inv, d_epi = (PROBE_MS[("dense", V0)][i] for i in (2, 3, 4, 5))
    rows = []
    for (mode, v), (a, rq, b, unp, inv, epi) in sorted(PROBE_MS.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        model_rsp = v / V0 if mode == "dense" else (RANK * HIDDEN + v * RANK) / (V0 * HIDDEN)
        rows.append({"mode": mode, "vocab": v,
                     "rsp_probe_ratio": round((a + b) / d_b, 4), "rsp_model_ratio": round(model_rsp, 4),
                     "unpack_probe_ratio": round(unp / d_unp, 4), "epilogue_probe_ratio": round(epi / d_epi, 4),
                     "invalidate_probe_ratio": round(inv / d_inv, 4), "v_ratio": round(v / V0, 4)})
    return rows


def _stage_delays_ms(cal, stage_name, kind, detail=None):
    """Median over the measured tokens of the token-tail delay of (stage, instruction kind[, detail]), in ms."""
    mask = _tail_mask(cal.program)
    stage, got = None, []
    for i, ins in enumerate(cal.program):
        if mask[i] and ins.kind == "STAGE_BEG":
            stage = ins.detail
        if mask[i] and stage == stage_name and ins.kind == kind and (detail is None or ins.detail == detail):
            got.append(ins.delay)
        if ins.kind == "STAGE_END":
            stage = None
    got.sort()
    return got[len(got) // 2] / TICKS_PER_MS


def e2e_read_path_check():
    """Tick's V-scaled head-stage CPU time and invalidate vs the console probe of the e2e read path (cached unpack)."""
    cal = calibrate("p5_sd8_hold_steady", capture_root=BROOT, sessions=BSESSIONS)
    rows = []
    for (mode, v), (inv, unp) in sorted(PROBE_E2E_READ_MS.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        out = vocab_transform(v, "dense" if mode == "dense" else "factor128", "linear")(cal)
        cpu = _stage_delays_ms(out, "head", "STAGE_END") - (FACTOR_REQUANT_MS if mode != "dense" else 0.0)
        model_inv = _stage_delays_ms(out, "head", "CACHE_END", "invalidate")
        rows.append({"mode": mode, "vocab": v, "tick_head_cpu_ms": round(cpu, 3), "probe_cached_unpack_ms": unp,
                     "cpu_model_over_probe": round(cpu / unp, 3), "tick_invalidate_ms": round(model_inv, 4),
                     "probe_cached_invalidate_ms": inv, "inv_model_over_probe": round(model_inv / inv, 3)})
    return rows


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
                if stage == "head" and ins.kind == "STAGE_END":
                    if head_cpu == "linear":
                        delay = round(delay * ratio)   # output unpack is V-linear for either head (probe)
                    if head != "dense":
                        delay += FACTOR_REQUANT_TICKS  # rank-128 requantisation between head_a and head_b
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
        "evidence": ("SIM EXTRAPOLATED: e2e calibrated at V=8192 only; scaling ratios (not levels) grounded by console probes (RSP MAC-linear, unpack/logits V-linear, requant 0.141 ms)"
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


def write(rows, stem="vocab_whatif_v2"):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"artifact_kind": "Tick vocabulary what-if, not frozen ROM predictions; no console capture at V != 8192",
               "calibration": "CDB3 g5l2 p5_sd8_hold_steady (capacity.run_dense)",
               "rows": len(rows), "known_estimator_underestimate_bytes": KNOWN_ESTIMATOR_UNDERESTIMATE,
               "supersedes": "vocab_whatif_v1 (factorised head CPU post-handling wrongly scaled by the RSP MAC ratio)",
               "probe_ratio_check": probe_ratio_check(), "e2e_read_path_check": e2e_read_path_check()}
    (RESULTS / f"{stem}_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    write(sweep())
