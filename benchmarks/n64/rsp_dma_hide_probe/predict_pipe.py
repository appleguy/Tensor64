#!/usr/bin/env python3
"""Pre-registered SIM-PIPE-UNVALIDATED prediction of the DMA *instruction path* per tile (hide-arms probe).

Pipe is straight-line only and excludes the SP DMA engine, so each block is the executed (dynamic)
instruction trace of the libdragon DMAExec path with the DMA engine idle at the first poll:
  - a branch is replaced by a same-read placeholder op (it still occupies one SU slot),
  - +1 bubble per taken control transfer (Pipe's taken-branch rule).
All instructions here are SU, so nothing pairs; cycles = instructions + data stalls + bubbles.
The 1 KiB / 128 B transfer time, drain waits, RDRAM and DMEM contention are NOT predicted by Pipe.
Usage: predict_pipe.py [OUT_JSON]
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("rsp_pipe", ROOT / "codesign/event_sim/rsp_pipe.py")
pipe = importlib.util.module_from_spec(spec)
sys.modules["rsp_pipe"] = pipe
spec.loader.exec_module(pipe)

WAIT = """mfc0 t2, $4
andi t2, t2, 12
addu zero, t2, zero
nop"""
TAIL = """mfc0 t0, $5
addu zero, t0, zero
andi t0, t1, 0xFFF
sub t0, t1, t0
addi t0, -1
sll t0, 20
or t0, t0, t1
mtc0 s0, $1
{dirbranch}
mtc0 s4, $0
{write}
andi t0, s0, 7
add s4, t0
andi t2, 0xF
mfc0 t0, $4
and t0, t2
addu zero, t0, zero
mfc0 t0, $4
nop
nop"""
# DMAIn / DMAInAsync path (read: bgez taken to DMAIn1, then mtc0 READ)
IN_TAIL = TAIL.format(dirbranch="addu zero, t2, zero", write="mtc0 t0, $2")
# DMAOutAsync path (bgez not taken, extra b DMAInEnd taken, mtc0 WRITE in its delay slot)
OUT_TAIL = TAIL.format(dirbranch="addu zero, t2, zero", write="nop\nmtc0 t0, $3")
SETUP = """move s0, s2
li s4, 0x800
li t0, 1023
move t1, zero
addu ra, zero, zero
nop
nop
li t2, 0"""
SETUP_ACT = SETUP.replace("li s4, 0x800", "li s4, 0").replace("li t0, 1023", "li t0, 127").replace("li t2, 0", "li t2, 12")
SETUP_OUT = SETUP.replace("li s4, 0x800", "li s4, 0x0c0").replace("li t0, 1023", "li t0, 127").replace("li t2, 0", "li t2, -32768")
SETUP_ACT_ASYNC = SETUP.replace("li s4, 0x800", "li s4, 0xc00").replace("li t0, 1023", "li t0, 127")
# Output once per 8 tiles: s6 down-counter. Skipped path = addiu, bnez (taken to .Lskip_out), delay-slot nop.
OUT8_SKIP = "addiu s6, s6, -1\naddu zero, s6, zero\nnop"
OUT8_FIRE = OUT8_SKIP + "\n" + SETUP_OUT + "\n" + OUT_TAIL + "\nli s6, 8"
BLOCKS = {
    # name: (listing, taken control transfers)
    "wait_idle_poll": (WAIT, 0),
    "prefetch_issue": (SETUP + "\n" + IN_TAIL, 4),        # jal, b DMAExec, bgez, jr ra
    "activation_blocking_dma_in": (SETUP_ACT + "\n" + IN_TAIL, 4),   # +poll iterations while busy: NOT predicted
    "output_dma_out_async": (SETUP_OUT + "\n" + OUT_TAIL, 5),        # jal, b, b DMAInEnd, jr ra (+bgez not taken)
    "activation_async_dma_in": (SETUP_ACT_ASYNC + "\n" + IN_TAIL, 4),   # same path as the weight prefetch, 128 B, no poll
    "out8_counter_skip_tile": (OUT8_SKIP, 1),                           # bnez taken: +1 bubble
    "out8_counter_fire_tile": (OUT8_FIRE, 5),                           # bnez not taken; output block's 5 transfers
}


def cycles(text, taken):
    res = pipe.simulate(pipe.parse_listing(text))
    return res.cycles + taken, res.instruction_count


def main(out=None):
    r = {k: dict(zip(("cycles", "instructions"), cycles(*v))) for k, v in BLOCKS.items()}
    pf8 = r["wait_idle_poll"]["cycles"] + r["prefetch_issue"]["cycles"]
    pred_tile = {
        "pf8_minus_nodma": pf8,
        "pf_minus_pf8": 0,
        "pfact_minus_pf": r["activation_blocking_dma_in"]["cycles"],
        "pfout_minus_pf": r["output_dma_out_async"]["cycles"],
    }
    pred_tile["all_minus_nodma"] = pf8 + pred_tile["pfact_minus_pf"] + pred_tile["pfout_minus_pf"]
    out8 = (7 * r["out8_counter_skip_tile"]["cycles"] + r["out8_counter_fire_tile"]["cycles"]) / 8
    pred_tile["pfhide_minus_pf"] = r["activation_async_dma_in"]["cycles"]
    pred_tile["pfout8_minus_pf"] = round(out8, 2)
    pred_tile["prod_minus_nodma"] = round(pf8 + pred_tile["pfhide_minus_pf"] + out8, 2)
    pred_tile["saving_hide_vs_block_pfact_minus_pfhide"] = pred_tile["pfact_minus_pf"] - pred_tile["pfhide_minus_pf"]
    doc = {"label": "SIM-PIPE-UNVALIDATED instruction path only; unit = RSP clocks per tile; DMA engine/latency/contention not modeled",
           "blocks": r, "predicted_rsp_clk_per_tile": pred_tile,
           "other_priors_to_test": {
               "ares_emulator_run_20261024_1909_rsp_clk": "see ares_analysis.json (EMU, DMA timing not authoritative)",
               "old_measured_phys_1KiB_issue_to_drain_36_to_39_MB_per_s": "would put 1 KiB at ~26-28 us ~ 1,640-1,770 RSP clk > tile: pf_minus_pf8 would be ~ +800 clk/tile if it applied here",
               "physical_priors_from_run_20261024_1912_1913_PHYS": "pfact-pf 68.7 (instruction 35 + about 33.7 wait), pf-pf8 +20.3 transfer exposure, pfout-pf 45.2, all 166.0; if the wait is hidden pfhide-pf should land near the issue path plus any engine/DMEM contention",
               "falsifiable_hypotheses": "H1 pfhide-pf within 35 +/- 10 (wait hidden, issue path paid); H2 pfhide-pf >> 45 (queue behind the 1 KiB weight DMA or DMEM contention costs the saving); H3 pfout8-pf near 45.2/8 + counter path, not 45.2",
               "production_stage_upper_bound": "1060.815 - 867.96 = 192.9 clk/tile above the no-DMA standalone tile (includes everything outside the body)"}}
    text = json.dumps(doc, indent=2)
    if out:
        Path(out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
