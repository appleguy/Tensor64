"""Fail-closed correction for Tick's VSum sign miss.

The old conditional replay stripped CPU reduce/invalidate/unpack, but assumed
unchanged RSP/SP-DMA service and PI overlap while the opt-in actually merges
two ValueDot commands, changes KO/KA scratch and their DMA scheduling.
Unknown physical service is an UNKNOWN, not a zero-duration event.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREREG=HERE/"HOLDOUT_PREDICTIONS.json"
HEADS_PER_TOKEN=20*8
V_CHUNKS_PER_HEAD=16


def shape_delta() -> dict:
    """Per-token operation and SP DMA geometry established directly by code."""
    return {
        "heads": HEADS_PER_TOKEN,
        "value_commands_off": 2*HEADS_PER_TOKEN,
        "value_commands_on": HEADS_PER_TOKEN,
        "value_body_chunks_off": HEADS_PER_TOKEN*V_CHUNKS_PER_HEAD,
        "value_body_chunks_on": HEADS_PER_TOKEN*V_CHUNKS_PER_HEAD,
        "value_bank_input_bytes_off": HEADS_PER_TOKEN*16*1024,
        "value_bank_input_bytes_on": HEADS_PER_TOKEN*16*1024,
        "value_activation_input_bytes_off": HEADS_PER_TOKEN*2*256,
        "value_activation_input_bytes_on": HEADS_PER_TOKEN*512,
        "value_output_bytes_off": HEADS_PER_TOKEN*2*256,
        "value_output_bytes_on": HEADS_PER_TOKEN*256,
        "rsp_ka_bytes_off": 256,"rsp_ka_bytes_on":512,
        "rsp_ko_offset_off":0x900,"rsp_ko_offset_on":0xA00,
        "rsp_sp_dma_exclusive_new_price":None,
        "rsp_command_exclusive_new_price":None,
        "pi_sp_overlap_delta":None,
    }


def calibrated_report(predicted_ms=-0.789952, observed_ms=1.881) -> dict:
    if not (predicted_ms < 0 < observed_ms):
        raise ValueError("signed preregistration/observation mismatch")
    if shape_delta()["value_body_chunks_off"] != shape_delta()["value_body_chunks_on"]:
        raise AssertionError("16-chunk V arithmetic contract drift")
    result={
        "schema":"g3-tick-vsum-sign-miss-v1",
        "counterfactual":"VSum on minus baseline off, ms per token",
        "preregistered_conditional_delta_ms":predicted_ms,
        "physical_observed_delta_ms":observed_ms,
        "unmodeled_delta_ms":round(observed_ms-predicted_ms,6),
        "physical_exclusive_cause_known":False,
        "price_status":"INCOMPLETE_NEEDS_RSP_SP_DMA_AND_PI_ARBITRATION",
        "graph_patch":"Do not remove V second CPU services without replacing two ValueDot command instances with one 16-chunk command and accounting for activation/output SP-DMA plus PI/SP arbitration, RSP queue occupancy, overlay layout, and IRQ dispatch. Each unmeasured service must remain an explicit price obligation.",
        "source_provenance":"lever3/stage_vsum.py patch_rsp+patch_pipeline and lever3/tick_vsum.py; physical +1.881 ms supplied by tensor64-lead",
        "geometry":shape_delta(),
        "certified":False,
    }
    return result


def require_exclusive_prices(inp: dict) -> dict:
    """No signed prediction without independent RSP, SP-DMA and PI overlap prices."""
    required=("rsp_command_exclusive_delta_ms","sp_dma_exclusive_delta_ms",
              "pi_sp_overlap_delta_ms")
    missing=[k for k in required if inp.get(k) is None]
    if missing:
        raise ValueError("cannot price VSum (unsupported exclusive physical services): "+
                         ", ".join(missing))
    base=inp.get("cpu_exposed_delta_ms")
    if base is None:
        raise ValueError("missing exposed CPU delta; nominal CPU saved is not elapsed")
    return {"conditional_delta_ms":round(base+sum(inp[k] for k in required),6),
            "certified":False,"uncertainty":"physical controls and held-out validation still required"}


def write_report(out: Path) -> None:
    # Keep prereg immutable; emit a separately versioned correction record.
    if not PREREG.is_file():
        raise ValueError("original preregistration missing")
    r=calibrated_report()
    out.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    write_report(HERE/"VSUM_MODEL_CORRECTION.json")
    print(json.dumps(calibrated_report(),sort_keys=True))
