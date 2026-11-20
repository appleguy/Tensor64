#!/usr/bin/env python3
"""Uncertified Tick delta for the staged RSP-resident G3 attention ladder.

Uses Tick's actual baseline/report and physical SP-DMA calibration, plus a
*static instruction count* for the unmeasured RSP head. Does not call this
a measured hardware speedup or an end-to-end certified Tick fit.
"""
from __future__ import annotations
import json
from pathlib import Path

LANE=Path(__file__).resolve().parent
ROOT=LANE.parents[1]
TICK=ROOT/"codesign/tick_e2e"
RSP_HZ=62_500_000
TICKS_PER_MS=46875
HEADS_PER_TOKEN=5*2*2*8
POSITIONS_PER_TOKEN=[min(256,128+i+1) for i in range(128)]

def count_regions():
    lines=(LANE/"rsp_head_body.S.inc").read_text().splitlines()
    labels={line[:-1]:i for i,line in enumerate(lines) if line.startswith(".Lhead_") and line.endswith(":")}
    def count(begin,end):
        values=lines[labels[begin]+1:labels[end]]
        return sum(1 for line in values if line.strip() and
            not line.strip().startswith(("/*","*/","*",".Lhead_")))
    parts={
      "score_per_pass":count(".Lhead_score",".Lhead_do_softmax"),
      "max_per_position":count(".Lhead_max_loop",".Lhead_max_keep")+count(".Lhead_max_keep",".Lhead_exp_loop"),
      "exp_per_position":count(".Lhead_exp_loop",".Lhead_exp_zero")+
            count(".Lhead_exp_ready",".Lhead_exp_keep")+
            count(".Lhead_exp_keep",".Lhead_norm_bits"),
      "code_per_active_position":count(".Lhead_ratio_loop",".Lhead_tail_zero")+9,
      "code_per_padded_position":count(".Lhead_tail_zero",".Lhead_ratio_clamped")+9,
    }
    total_positions=sum(POSITIONS_PER_TOKEN)*HEADS_PER_TOKEN/len(POSITIONS_PER_TOKEN)
    padded=(256-sum(POSITIONS_PER_TOKEN)/len(POSITIONS_PER_TOKEN))*HEADS_PER_TOKEN
    cycles=total_positions*(2*parts["score_per_pass"]+parts["max_per_position"]+
                              parts["exp_per_position"]+parts["code_per_active_position"])+padded*parts["code_per_padded_position"]
    # Extra scalar branches, queue housekeeping and VU scoreboard are unfit.
    return parts,round(cycles),round(cycles/RSP_HZ*1000,4),total_positions,padded

def dma_price():
    capture=json.loads((TICK/"g3_sp_dma_occupancy_calibration.json").read_text())
    s=capture["occupancy"]
    def ticks(kind,width,profile,field):
        matches=[e for e in s if e["direction"]==kind and e["width"]==width
                 and e["height"]==1 and e["mode"]==profile]
        assert len(matches)==1,(kind,width,profile)
        return matches[0][field]
    # Three extra RSP DMA transfers: raw-K read and packed scales read,
    # wcode publish; stats and descriptor each bounded by 512B arm.
    lower= (2*ticks("read_to_sp",1024,"pi_idle","median_busy_lower_ticks")
       +3*ticks("write_to_rdram",512,"pi_idle","median_busy_lower_ticks"))
    upper= (2*ticks("read_to_sp",1024,"pi_stream","median_issue_to_observed_idle_upper_ticks")
       +3*ticks("write_to_rdram",512,"pi_stream","median_issue_to_observed_idle_upper_ticks"))
    return {"lower_ms":round(lower*HEADS_PER_TOKEN/TICKS_PER_MS,4),
            "upper_ms":round(upper*HEADS_PER_TOKEN/TICKS_PER_MS,4),
            "scope":"extra raw/scales DMAs plus stats/WCode/descriptor proxy; no overlap guarantees"}

def main():
    tick=json.loads((LANE/"tick-baseline/report.json").read_text())
    physical=783.774520
    parts,cycles,rsp_ms,n,pad=count_regions()
    dma=dma_price()
    rsp_compute_low=rsp_ms
    rsp_compute_high=rsp_ms*1.6 # scalar stalls and branch/VI uncertainty, NOT calibration.
    a_extra_min=rsp_compute_low+dma["lower_ms"]
    a_extra_max=rsp_compute_high+dma["upper_ms"]
    # Bracket CPU FP32 softmax saved by the observed following-Q gap.
    softmax_bound=(0.0,107.5)
    scale_pack_bound=(0.0,107.0) # 160x calibrated 512-element CPU quant workload upper proxy
    # Command saving: prior A/B 640->320 commands yielded 0.447ms.
    saved_b_over_a=0.447/320*640
    def interval(cmd_ms):
        best=physical+a_extra_min-softmax_bound[1]+scale_pack_bound[0]-cmd_ms
        worst=physical+a_extra_max-softmax_bound[0]+scale_pack_bound[1]-cmd_ms
        return [round(best,3),round(worst,3)]
    # Illustrative nominal CPU split, explicitly unmeasured (no claim of fit).
    nominal_softmax=80.0
    nominal_pack=25.0
    nominal_dma=(dma["lower_ms"]+dma["upper_ms"])/2
    nominal_a=physical+rsp_ms+nominal_dma+nominal_pack-nominal_softmax
    result={
      "schema":"g3.rsp-head.tick-uncertified.v1",
      "physical_reference_ms":physical,
      "physical_target_ms":750.0,
      "tick_priced_only_baseline_ms":tick["priced_only_replay_ms"],
      "tick_priced_events":tick["priced_events"],
      "tick_unpriced_events":tick["unpriced_events"],
      "tick_graph_complete":tick["graph_complete"],
      "heads_per_token":HEADS_PER_TOKEN,
      "avg_active_context":sum(POSITIONS_PER_TOKEN)/len(POSITIONS_PER_TOKEN),
      "rsp_softmax_static_instruction_model":parts,
      "new_rsp_softmax_nominal_instructions_per_token":cycles,
      "new_rsp_softmax_single_cycle_lower_ms":rsp_ms,
      "new_rsp_softmax_uncalibrated_upper_ms":round(rsp_compute_high,4),
      "new_sp_dma":dma,
      "cpu_fp32_softmax_saved_ms_bound":[*softmax_bound],
      "cpu_fixed_scale_pack_ms_bound":[*scale_pack_bound],
      "conditional_command_saving_b_vs_a_ms":round(saved_b_over_a,4),
      "rungs":{
        "a_rsp_softmax_cpu_sequences":{"physical_ms_interval":interval(0),
                  "tick_priced_only_nominal_ms":round(tick["priced_only_replay_ms"]+
                    (nominal_a-physical),3),
                  "hypothetical_nominal_ms":round(nominal_a,3),"new_rsp_command_count":800,
                  "waits_remaining":"CPU waits for K; still sequences V, final V wait"},
        "b_fused_head":{"physical_ms_interval":interval(saved_b_over_a),
                  "tick_priced_only_nominal_ms":round(tick["priced_only_replay_ms"]+
                    (nominal_a-physical)-saved_b_over_a,3),
                  "hypothetical_nominal_ms":round(nominal_a-saved_b_over_a,3),
                  "new_rsp_command_count":160,
                  "waits_removed":"160 K->CPU softmax->V handoffs; only final head wait remains"},
        "c_norm_activation_quant":{"physical_ms_interval":None,
                  "reason":"not implemented; separate fixed numeric quality and RSP overlay needed; unpriced"}
      },
      "uncertainty":"not certified: physical gap after Q 107.5ms is not a softmax measurement, instruction timing and CPU scale packing unmeasured, Tick baseline has 27k+ unpriced events",
      "measurement_gate":"do not infer a 750ms token result until 128/128 RSP-vs-C replay and isolated ABBA console runs"}
    (LANE/"tick-ladder.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:result[k] for k in ("heads_per_token","new_rsp_softmax_single_cycle_lower_ms","new_sp_dma","rungs","tick_unpriced_events","uncertainty")},indent=2))

if __name__=="__main__":
    main()
