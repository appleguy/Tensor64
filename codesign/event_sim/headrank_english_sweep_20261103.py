"""Read-only generalized rank/vocabulary sweep against existing Tick calibration.

NOTE: Only the rank=128 physical ratio and 8K full e2e timing are grounded.
Do not treat rank!=128, V>16K, tied input, or placement changes as measurements.
No model files, source predictions, snapshots, or GPU/console state are touched.
"""
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from datetime import datetime, timezone

from codesign.event_sim import vocab_whatif as vw
from codesign.event_sim.freeze_pifast import PI_RATIO

ROOT = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
OUT = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/tensor64-headrank-20261103")
OUT.mkdir(parents=True, exist_ok=True)
SHAPE = (5, 1344)
VOCABS = (8192, 16384, 24576, 32768)
RANKS = (64, 96, 128, 192, 256)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def annotate(row, rank, vocab, mode):
    r = dict(row)
    r["rank"] = rank if rank else 512
    r["head_variant"] = mode
    r["vocab_size"] = vocab
    r["head_macs"] = (rank * vw.HIDDEN + vocab * rank) if rank else vocab * vw.HIDDEN
    r["output_head_resident_bytes"] = vw.head_resident_bytes(vocab, "factor128" if rank else "dense")
    r["input_embedding_cart_bytes"] = vw.int4_bytes(vocab, vw.HIDDEN)
    r["rdram_share_strict"] = round(r["rdram_estimate_bytes"] / vw.STRICT, 4)
    r["head_share_strict"] = round(r["output_head_resident_bytes"] / vw.STRICT, 4)
    r["rdram_share_stretch"] = round(r["rdram_estimate_bytes"] / vw.STRETCH, 4)
    r["head_macro_ms_proxy"] = round(40.4851 * r["head_macs"] / (8192 * vw.HIDDEN), 3)
    r["read_unpacked_ms_proxy"] = round(2.4153 * vocab / 8192, 3)
    r["cpu_epilogue_ms_proxy"] = round(3.2814 * vocab / 8192, 3)
    r["head_plus_tail_ms_proxy"] = round(r["head_macro_ms_proxy"] + r["read_unpacked_ms_proxy"] + r["cpu_epilogue_ms_proxy"], 3)
    r["head_plus_tail_fraction_wall_proxy"] = round(r["head_plus_tail_ms_proxy"] / r["wall_ms_token"], 4)
    r["rdram_fit_with_known_underestimate_strict"] = r["rdram_plus_known_underestimate_bytes"] <= vw.STRICT
    # Counterfactual if embedding and output head are jointly trained to share
    # rank-r vocabulary matrix. THIS IS NOT an implemented N64 ABI.
    r["tied_input_rom_upper_saving_bytes"] = r["input_embedding_cart_bytes"] if rank else 0
    r["tied_input_rom_estimate_bytes"] = r["rom_estimate_bytes"] - r["tied_input_rom_upper_saving_bytes"]
    r["evidence_class"] = (
        "SIM EXTRAPOLATED: V8K e2e calibrated; V12/16K rank128 HEAD physical ratios only; "
        "other ranks & V24/32K MAC-linear hypotheses; rank128 requant term reused at other ranks; "
        "no real tied input or measured quality"
    )
    return r

def main():
    start = time.monotonic()
    rows = []
    for vocab in VOCABS:
        base = vw.whatif_row(SHAPE[0], SHAPE[1], vocab, PI_RATIO, head="dense", head_cpu="linear")
        rows.append(annotate(base, None, vocab, "dense-untied-or-weight-tied"))
        for rank in RANKS:
            vw.RANK = rank
            v = vw.whatif_row(SHAPE[0], SHAPE[1], vocab, PI_RATIO, head="factor128", head_cpu="linear")
            rows.append(annotate(v, rank, vocab, "factorised-untied"))
            if rank == 128 and vocab == 16384:
                assert abs(v["wall_ms_token"] - 827.127) < 0.001, v["wall_ms_token"]
        print("Tick simulation completed V=",vocab,flush=True)

    for r in rows:
        assert r["rdram_estimate_bytes"] > 0
        assert r["rom_estimate_bytes"] > 0
        assert r["head_plus_tail_fraction_wall_proxy"] < 1

    f = OUT / "headrank_sweep_v1.csv"
    with f.open("w",newline="") as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "scope": "head rank x vocabulary: dense vs factorised untied, shape G5 R2 F1344 fast PI, p5_sd8_hold_steady",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_revision": "current tree - source bytes SHA pinned below",
        "sources_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [ROOT/"codesign/event_sim/vocab_whatif.py",
                      ROOT/"codesign/event_sim/capacity.py",
                      ROOT/"codesign/event_sim/results/vocab_whatif_v2_summary.json"]
        },
        "hypotheses": [
            "All V24K and V32K rows are extrapolated beyond physical V16K head probes",
            "All rank !=128 rows are interpolations/extrapolations from MAC throughput, not physical RSP ratios",
            "Generalized ranks reuse measured rank128 0.141ms requantization",
            "Input embedding remains 512-wide and cart-resident, independent of untied output head",
            "Tied input ROM savings is a hypothetical alternative and requires new training, input kernel, exact pack and ABI",
            "RDRAM estimate is additive, not a real linker map; its underestimate correction derives from prior ROM",
            "CPU head output unpack/argmax remains O(vocab); peak overlap and RSP on-the-fly selection not modeled",
            "No trained-model or distillation quality results; no GPU or physical SC64 execution",
        ],
        "strict_rdram_bytes": vw.STRICT,
        "stretch_rdram_bytes": vw.STRETCH,
        "physical_rdram_bytes": 8388608,
        "known_estimator_underestimate_bytes": vw.KNOWN_ESTIMATOR_UNDERESTIMATE,
        "rows": len(rows),
        "rank_options": RANKS,
        "vocab_options": VOCABS,
        "elapsed_s": round(time.monotonic()-start,2),
    }
    (OUT/"headrank_manifest_v1.json").write_text(json.dumps(manifest,indent=2))
    (OUT/"COMPLETED.txt").write_text("COMPLETED\n"+sha(f)+"  headrank_sweep_v1.csv\n")
    print("RESULTS",f, sha(f), "rows",len(rows),"elapsed",manifest["elapsed_s"],flush=True)
    for r in rows:
        if r["vocab_size"] in (16384,32768) and r["rank"] in (96,128,192,256,512):
            print({k:r[k] for k in (
                "vocab_size","rank","head_variant","wall_ms_token","rdram_estimate_bytes",
                "rdram_plus_known_underestimate_bytes","output_head_resident_bytes",
                "head_plus_tail_fraction_wall_proxy")},flush=True)

if __name__ == "__main__":
    main()
