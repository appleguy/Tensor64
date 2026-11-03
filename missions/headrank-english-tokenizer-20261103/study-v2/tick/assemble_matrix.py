"""Combine SIM timings with source-derived placement/tying accounting.

This is a screening matrix, never an executable-layout or quality certificate.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from sweep import geometry, tiled_bytes, sha, ROOT, PHYSICAL

STRICT, STRETCH = 7597480, 8357228
DENSE_NONHEAD_ESTIMATE = 7454880 - 2113536
KNOWN_OLD_MISS = 671824
BULK_FAST_BYTES_PER_MS = 65536 / (157872 / 46875)
BULK_CTRL_BYTES_PER_MS = 65536 / (207422 / 46875)


def buffer_delta(vocab, rank):
    # Rank128 intermediates exist even in dense baseline; dense keeps those arrays.
    middle = 0 if rank == 512 else 8 * (rank - 128)
    return 8 * (vocab - 8192) + max(0, 4 * vocab - 65536) + middle


def make_row(timing, residency, embedding):
    vocab, rank = int(timing["vocab"]), int(timing["rank"])
    g = geometry(vocab, rank)
    factor = rank != 512
    stream_window_payload = tiled_bytes(128, g["head_b_storage_cols"])
    stream_window = (stream_window_payload + 63) // 64 * 64
    stream_dma_bytes = (vocab // 128) * stream_window
    resident_head = g["head_bytes"] if residency == "resident" else g["head_a_bytes"] + 2 * stream_window
    # Input staging is explicit but not charged twice into a measured aggregate:
    # existing base input buffers are unidentified, so report unresolved incremental staging.
    subtotal = DENSE_NONHEAD_ESTIMATE + resident_head + buffer_delta(vocab, rank)
    sensitivity = subtotal + KNOWN_OLD_MISS
    untied_input = g["separate_dense_input_bytes"] if embedding == "untied" else 0
    rom_payload = 16564224 - 2113536 + g["head_bytes"] + untied_input
    status = "QUALIFY"
    if (vocab, rank, residency, embedding) == (16384, 128, "resident", "untied"):
        status = "ADOPT PROVISIONALLY geometry; residency unqualified"
    elif rank == 96:
        status = "DEFER padded96: almost no saving vs128; compact-tail timing OPEN"
    elif rank == 192 and vocab == 16384 and embedding == "untied":
        status = "QUALIFY FIRST"
    elif rank == 512:
        status = "QUALITY CONTROL; placement must qualify"
    if sensitivity > PHYSICAL and residency == "resident":
        status = "REJECT THIS additive resident scenario; actual champion substitution OPEN"
    return {
        "vocab": vocab, "rank": rank, "head_residency": residency,
        "embedding_architecture": embedding, "head_bytes": g["head_bytes"],
        "head_a_resident_bytes": g["head_a_bytes"] if factor else 0,
        "head_resident_or_staged_bytes": resident_head,
        "stream_window_rows": 128 if residency == "streamed" else 0,
        "stream_window_count": 2 if residency == "streamed" else 0,
        "stream_window_bytes": stream_window if residency == "streamed" else 0,
        "stream_window_payload_bytes": stream_window_payload if residency == "streamed" else 0,
        "stream_window_alignment_bytes": 64 if residency == "streamed" else 0,
        "streamed_head_dma_bytes_with_aligned_windows": stream_dma_bytes if residency == "streamed" else 0,
        "streamed_window_padding_cart_bytes": stream_dma_bytes-g["head_b_bytes"] if residency == "streamed" else 0,
        "streamed_head_bytes_per_generated_token": g["head_b_bytes"] if residency == "streamed" else 0,
        "dense_separate_input_cart_bytes": untied_input,
        "untied_rowpacked_input_cart_bytes": 272*vocab if embedding == "untied" else 0,
        "untied_rowpacked_input_extra_cart_bytes": 14*vocab if embedding == "untied" else 0,
        "untied_row_stage_bytes_if_rowpacked": 272 if embedding == "untied" else 0,
        "untied_full_8row_tile_gather_payload_bytes": 2064 if embedding == "untied" else 0,
        "tied_input_projection_macs_per_input_token": 512*rank if factor and embedding == "tied" else 0,
        "tied_a_transpose_copy_payload_if_new_layout": tiled_bytes(512, rank) if factor and embedding == "tied" else 0,
        "tied_transpose_copy_is_not_proof_of_exact_qat_tying": factor and embedding == "tied",
        "additional_input_workspace_and_dma_cost_qualified": False,
        "vocabulary_rank_buffer_delta_bytes": buffer_delta(vocab, rank),
        "old_dense_anchor_adjusted_subtotal_bytes": subtotal,
        "old_dense_anchor_plus_historical_miss_sensitivity_bytes": sensitivity,
        "screen_strict": sensitivity <= STRICT,
        "screen_stretch": sensitivity <= STRETCH,
        "screen_physical": sensitivity <= PHYSICAL,
        "screen_stretch_margin_bytes": STRETCH-sensitivity,
        "actual_linked_peak_bytes": None,
        "physical_fit_qualified": False,
        "head_input_plus_old_body_rom_payload_bytes": rom_payload,
        "rom_payload_screen_64m_minus_usb_save": rom_payload <= 65929216,
        "rom_placement_and_engram_sd_qualified": False,
        "legacy_tick_resident_ms": float(timing["legacy_tick_ms"]),
        "padded_tick_resident_ms": float(timing["padded_tick_ms"]),
        "resident_only_break_even_bytes_per_token_gain_pct": float(timing["required_bytes_per_token_gain_pct"]),
        "stream_bw_equivalent_fast_64k_ms": round(stream_dma_bytes/BULK_FAST_BYTES_PER_MS,6) if residency=="streamed" else 0,
        "stream_bw_equivalent_ctrl_64k_ms": round(stream_dma_bytes/BULK_CTRL_BYTES_PER_MS,6) if residency=="streamed" else 0,
        "actual_stream_added_latency_ms": None,
        "additional_tied_input_projection_latency_ms": None if embedding=="tied" and factor else 0,
        "trained_bpb": None, "answer_quality": None,
        "recommendation": status,
        "pareto_status": "quality and physical-peak axes missing; no final Pareto dominance claim",
        "evidence": "SIM resident dense-shape timing; ANALYTIC tile/storage/stream/tying scenarios",
        "unpriced": "actual linker/lifetimes, input gather/projection, tokenizer encoder/decoder, chunk setup, cache contention, sampler/display",
    }


def run(tick, out):
    out.mkdir(parents=True, exist_ok=False)
    source = tick / "tick_30_arms.csv"
    timings = list(csv.DictReader(source.open()))
    assert len(timings) == 30
    rows = [make_row(t, p, e) for t in timings for p in ("resident", "streamed") for e in ("untied", "tied")]
    with (out/"pareto_120_scenarios.csv").open("x", newline="") as fh:
        writer=csv.DictWriter(fh, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    compact=[]
    for v in (8192,12288,16384,24576,32768):
        compact.append({
            "vocab":v,"logical_rank":96,"a_bytes":24768,
            "compact_b_bytes":v*96//2+(v//8)*2*2,
            "total_head_bytes":24768+v*96//2+(v//8)*2*2,
            "RSP_macs":96*512+v*64,"CPU_tail_macs":v*32,
            "head_latency_ms":None,"evidence":"ANALYTIC x5v6 32-column CPU-tail shape; no head timing measurement",
        })
    (out/"rank96_compact_alternative.json").write_text(json.dumps(compact,indent=2)+"\n")
    report = {
        "schema":"tensor64-headrank-pareto-v2","scenario_count":len(rows),"actual_fit_qualified":0,
        "tick_csv_sha256":sha(source),"generator_sha256":sha(__file__),
        "memory_contract_sha256":sha(ROOT/"missions/headrank-english-tokenizer-20261103/study-v2/memory/contract.json"),
        "parameters":{"dense_nonhead_estimator":DENSE_NONHEAD_ESTIMATE,"historical_miss":KNOWN_OLD_MISS,
            "stream_rows":128,"stream_banks":2,"stream_alignment_bytes":64,"fast_64k_bytes_per_ms":BULK_FAST_BYTES_PER_MS,
            "ctrl_64k_bytes_per_ms":BULK_CTRL_BYTES_PER_MS},
        "limits":[
            "The671824B historical miss is sensitivity only, not a guaranteed additive correction.",
            "Do not apply this dense-shape subtotal to the champion MoE.",
            "A streamed matrix still occupies cartridge backing storage; A is resident for factor heads.",
            "Window reservation and transfer use64B aligned stride; base ROM column excludes separately reported window padding and unpriced headers.",
            "64KiB PHYS PI rate is only a bandwidth-equivalent price, not measured 8KiB-window or end-to-end streaming latency.",
            "Tied factor math removes the dense input table; actual transposed quantization/kernel and workspace remain OPEN.",
            "Dense here is truly untied only in untied scenario; legacy dense Tick ROM assumed dense input/output sharing.",
            "2064B input gather is tile payload, not a measured contiguous DMA or aligned wire-byte count; dense tying has zero added projection but nonzero lookup work.",
            "Rank96 compact path retains memory advantage but adds unmeasured CPU tail and extra partial-tile scales.",
            "Budget booleans screen an incomplete analytic scenario; all actual-linked peaks and quality metrics remain null.",
        ],
        "outputs":{p.name:sha(p) for p in out.iterdir() if p.is_file()},
    }
    (out/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"rows":len(rows),"qualified":0,"csv_sha256":sha(out/"pareto_120_scenarios.csv")}))
    for row in rows:
        if row["embedding_architecture"]=="untied" and row["head_residency"]=="resident" and (
            row["vocab"]==16384 or (row["rank"]==128 and row["vocab"] in (12288,24576,32768))):
            print(json.dumps({k:row[k] for k in ["vocab","rank","head_bytes","padded_tick_resident_ms",
                "old_dense_anchor_plus_historical_miss_sensitivity_bytes","screen_stretch_margin_bytes",
                "resident_only_break_even_bytes_per_token_gain_pct"]}))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--tick",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();run(args.tick,args.out)
