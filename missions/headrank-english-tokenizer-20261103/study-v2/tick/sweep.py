"""SCO-513 v2: immutable legacy reproduction plus explicit executable-shape hypotheses.

CPU only. No source calibration or frozen predictions are modified.
Private outputs are write-once. All timings are SIM; placement/tie costs ANALYTIC.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from codesign.event_sim import capacity, vocab_whatif as vw
from codesign.event_sim import headrank_english_sweep_20261103 as legacy
from codesign.event_sim.freeze_pifast import PI_RATIO

VOCABS = (8192, 12288, 16384, 24576, 32768)
RANKS = (64, 96, 128, 192, 256, 512)
EXPECTED_LEGACY_SHA = "81e7c83fe821611cae7551b1eccac00d65e43d43ac6f3ea7f1fd255a6a890576"
ORIGINAL = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/tensor64-headrank-20261103")
PHYSICAL = 8388608


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tiled_bytes(rows, cols):
    """Current 8x64 INT4 tile + two scale bytes; no row-padding needed here."""
    if rows <= 0 or cols <= 0 or rows % 32:
        raise ValueError("current head GEMV requires positive rows divisible by 32")
    tiles = rows // 8 * math.ceil(cols / 64)
    return tiles * (256 + 2)


def geometry(vocab, rank):
    if vocab not in VOCABS or rank not in RANKS:
        raise ValueError("unregistered study geometry")
    dense = rank == 512
    bcols = 512 if dense else math.ceil(rank / 64) * 64
    a = 0 if dense else tiled_bytes(rank, 512)
    b = tiled_bytes(vocab, bcols)
    return {
        "vocab": vocab, "rank": rank, "head_type": "dense" if dense else "factorized",
        "logical_head_macs": vocab * 512 if dense else rank * (512 + vocab),
        "padded_head_macs": vocab * 512 if dense else rank * 512 + vocab * bcols,
        "head_a_bytes": a, "head_b_bytes": b, "head_bytes": a + b,
        "head_b_storage_cols": bcols,
        "separate_dense_input_bytes": tiled_bytes(vocab, 512),
        "rank_padding_required": bcols != rank and not dense,
        "parser_status": ("existing-rank-shape-only" if rank in (128,512) else
                         "needs-versioned-rank-parser-export") + ";current-model-header-fixed-V8192;full-output-raw-limit-V16384",
        "vocab_resize_and_export_qualified": vocab == 8192 and rank == 512,
        "geometry_evidence": "ANALYTIC: current rows32/cols64 GEMV and 8x64 tile storage",
    }


def execution_transform(vocab, rank):
    """Scales current Tick tail by padded MACs and rank-linear requant hypothesis."""
    dense = rank == 512
    saved = vw.RANK
    try:
        vw.RANK = rank
        original_transform = vw.vocab_transform(vocab, "dense" if dense else "factor128", "linear")
    finally:
        vw.RANK = saved
    geo = geometry(vocab, rank)
    ratio = geo["padded_head_macs"] / (8192 * 512)
    rq_delta = 0 if dense else round(vw.FACTOR_REQUANT_TICKS * rank / 128) - vw.FACTOR_REQUANT_TICKS

    def apply(cal):
        transformed = original_transform(cal)
        mask = vw._tail_mask(cal.program)
        stage = None
        head_ids = []
        program = []
        for index, ins in enumerate(transformed.program):
            delay = ins.delay
            if mask[index]:
                if ins.kind == "STAGE_BEG":
                    stage = ins.detail
                if stage == "head" and ins.kind == "RSP_SUBMIT" and ins.arg >> 12 == 0:
                    head_ids.append(ins.arg)
                if stage == "head" and ins.kind == "STAGE_END":
                    delay += rq_delta
                if ins.kind == "STAGE_END":
                    stage = None
            program.append(replace(ins, delay=delay) if delay != ins.delay else ins)
        rsp = dict(transformed.rsp_ticks)
        for ident in head_ids:
            rsp[ident] = round(cal.rsp_ticks[ident] * ratio)
        return replace(transformed, program=program, rsp_ticks=rsp)

    return apply


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_files(cal):
    files = [Path(__file__), ROOT / "codesign/event_sim/results/vocab_whatif_v2_summary.json"]
    files.extend(ROOT.joinpath("codesign/event_sim").glob("*.py"))
    files.extend(Path(p) for p in cal.input_paths)
    files.extend([
        ROOT / "benchmarks/n64/e2e_decoder_v1/main.c",
        ROOT / "benchmarks/n64/e2e_decoder_v1/e2e_core.c",
        ROOT / "benchmarks/n64/e2e_decoder_v1/e2e_core.h",
        ROOT / "scripts/x5v6_moe.py",
    ])
    return sorted(set(p.resolve() for p in files if p.is_file()))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    begin = time.monotonic()
    original_files = [ORIGINAL / "headrank_sweep_v1.csv", ORIGINAL / "headrank_manifest_v1.json",
                      ORIGINAL / "COMPLETED.txt"]
    guards = {str(p): sha(p) for p in original_files}
    if guards[str(original_files[0])] != EXPECTED_LEGACY_SHA:
        raise ValueError("original CSV differs from committed receipt; do not relabel it")

    cal = vw.calibrate("p5_sd8_hold_steady", capture_root=vw.BROOT, sessions=vw.BSESSIONS)
    pins = {str(p): sha(p) for p in source_files(cal)}
    (out / "legacy-reproduction").mkdir()
    old_out, old_rank = legacy.OUT, vw.RANK
    try:
        legacy.OUT = out / "legacy-reproduction"
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            legacy.main()
        (out / "legacy-reproduction/stdout.txt").write_text(capture.getvalue())
    finally:
        legacy.OUT = old_out
        vw.RANK = old_rank
    reproduced = sha(out / "legacy-reproduction/headrank_sweep_v1.csv")
    if reproduced != EXPECTED_LEGACY_SHA:
        raise AssertionError(f"legacy reproduction mismatch: {reproduced}")
    print("Legacy 24-arm CSV reproduced byte-for-byte.", flush=True)

    rows = []
    for vocab in VOCABS:
        for rank in RANKS:
            geo = geometry(vocab, rank)
            old_rank = vw.RANK
            try:
                vw.RANK = rank
                old = vw.whatif_row(5, 1344, vocab, PI_RATIO,
                    head="dense" if rank == 512 else "factor128", head_cpu="linear")
            finally:
                vw.RANK = old_rank
            corrected = capacity.run_dense(5, 2, 1344, PI_RATIO, "p5_sd8_hold_steady",
                calibration=cal, transform=execution_transform(vocab, rank))
            legacy_head = vw.int4_bytes(vocab, 512) if rank == 512 else (
                vw.int4_bytes(rank, 512) + vw.int4_bytes(vocab, rank))
            memory_weight_corrected = old["rdram_estimate_bytes"] + geo["head_bytes"] - legacy_head
            row = {
                **geo,
                "legacy_tick_ms": old["wall_ms_token"],
                "padded_tick_ms": round(corrected["wall_ms"], 6),
                "legacy_resident_estimate_bytes": old["rdram_estimate_bytes"],
                "head_padding_corrected_estimate_bytes": memory_weight_corrected,
                "legacy_plus_known_miss_bytes": old["rdram_plus_known_underestimate_bytes"],
                "padded_plus_known_miss_bytes": memory_weight_corrected + vw.KNOWN_ESTIMATOR_UNDERESTIMATE,
                "legacy_rom_bytes": old["rom_estimate_bytes"],
                "RSP_busy_ms": round(corrected["RSP_busy_ms"], 6),
                "CPU_work_ms": round(corrected["CPU_work_ms"], 6),
                "PI_busy_ms": round(corrected["PI_busy_ms"], 6),
                "rank128_requant_constant_ms": vw.FACTOR_REQUANT_MS if rank != 512 else 0,
                "rank_scaled_requant_hypothesis_ms": vw.FACTOR_REQUANT_MS * rank / 128 if rank != 512 else 0,
                "measured_head_rank": rank == 128 or rank == 512,
                "measured_head_vocab_range": vocab <= 16384,
                "full_workload_shape": "dense G5 R2 F1344, not MoE+Engram champion",
                "timing_evidence": "SIM: padded MAC-linear RSP, V-linear CPU; rank-scaled requant hypothesis",
                "memory_evidence": "ANALYTIC old additive anchor; omits V-buffer growth, tokenizer and real lifetimes",
                "quality_status": "UNTRAINED/UNQUALIFIED",
            }
            rows.append(row)
        print(f"Extended Tick V={vocab} complete.", flush=True)

    incumbent = next(r for r in rows if (r["vocab"], r["rank"]) == (16384, 128))
    if abs(incumbent["padded_tick_ms"] - 827.127) > 0.001:
        raise AssertionError("rank128/16K anchor changed")
    for row in rows:
        row["required_bytes_per_token_gain_pct"] = 100 * (
            row["padded_tick_ms"] / incumbent["padded_tick_ms"] - 1)
        for name, tier in (("strict", vw.STRICT), ("stretch", vw.STRETCH), ("physical", PHYSICAL)):
            row[f"legacy_padded_sensitivity_{name}_margin_bytes"] = tier - row["padded_plus_known_miss_bytes"]
        if row["head_bytes"] < 0 or row["padded_tick_ms"] <= 0:
            raise AssertionError("invalid row")
    write_csv(out / "tick_30_arms.csv", rows)

    ratio_rank = vw.RANK
    try:
        vw.RANK = 128
        ratios = vw.probe_ratio_check()
        read_path = vw.e2e_read_path_check()
    finally:
        vw.RANK = ratio_rank
    (out / "physical_ratio_audit.json").write_text(json.dumps({
        "evidence": "PHYS source-table ratios rechecked; no new physical capture",
        "probe_ratio_check": ratios, "e2e_read_path_check": read_path}, indent=2) + "\n")

    if any(sha(p) != digest for p, digest in guards.items()):
        raise AssertionError("original output changed during reproduction")
    if any(sha(p) != digest for p, digest in pins.items()):
        raise AssertionError("source/calibration changed during run; retain as invalid evidence")
    manifest = {
        "schema": "tensor64-headrank-study-v2", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": pins, "original_sha256_preserved": guards,
        "legacy_csv_reproduced_sha256": reproduced, "rows": len(rows),
        "strict_bytes": vw.STRICT, "stretch_bytes": vw.STRETCH, "physical_bytes": PHYSICAL,
        "known_old_estimator_miss_bytes": vw.KNOWN_ESTIMATOR_UNDERESTIMATE,
        "calibration_paths": cal.input_paths, "elapsed_s": round(time.monotonic() - begin, 3),
        "outputs": {p.name: sha(p) for p in sorted(out.glob("*")) if p.is_file()},
        "limits": [
            "SIM is old dense execution shape, not a current champion prediction",
            "Rank96 pads only B columns to128; rank stays96; parser/export support is not implemented",
            "Other ranks need rank-aware export/parser and packed correctness acceptance",
            "Rank-linear requant is sensitivity, not PHYS; probe ratio/absolute timing must not be conflated",
            "Head-stage control shape still inherits legacy one-command calibrated tail",
            "RDRAM values are deliberately historical additive estimates, not complete deployment memory",
            "No new hardware, GPU or trained quality measurements",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "COMPLETED.json").write_text(json.dumps({
        "status": "COMPLETED", "manifest_sha256": sha(out / "manifest.json"),
        "tick_csv_sha256": sha(out / "tick_30_arms.csv"),
        "legacy_24_exact": True, "rows": 30}, indent=2) + "\n")
    print(json.dumps({"status": "COMPLETED", "out": str(out), "csv_sha256": sha(out / "tick_30_arms.csv"),
                      "elapsed_s": manifest["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
