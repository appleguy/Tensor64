"""Offline USB text checks shared by the Q8 bench runner and log replay."""

import re
from importlib import import_module
from runpy import run_path
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/n64/tinybrain"))
import verify_q8_band  # noqa: E402
import q8_pi_log  # noqa: E402
import q8_sd_log  # noqa: E402
import q8_sd_duo  # noqa: E402
import q8_sd_place  # noqa: E402
import q8_sd_engine  # noqa: E402
import q8_sd_stream  # noqa: E402
import q8_sd_restart  # noqa: E402
import q8_pipe_log  # noqa: E402
import q8_scope_log  # noqa: E402
import q8_projection_log  # noqa: E402
import q8_mixed_log  # noqa: E402
import sc64_joint_log  # noqa: E402
import sc64_placement_log  # noqa: E402
import sc64_wide_log  # noqa: E402
import sc64_combine_log  # noqa: E402
import sc64_crossing_log  # noqa: E402
import sc64_issue_log  # noqa: E402
import sol5_submit_log  # noqa: E402
import v6_attention_log  # noqa: E402
import v6_attention_append_log  # noqa: E402
import v6_position_append_log  # noqa: E402
import v6_consumer_log  # noqa: E402
import v6_consumer_pi_log  # noqa: E402
import v6_consumer_stream_log  # noqa: E402
import v6_bank_pi_log  # noqa: E402
import v6_scale_real_log  # noqa: E402
import v6_prefill_pair_log  # noqa: E402
import v6_signed_pi_log  # noqa: E402
import v6_head_pipeline_log  # noqa: E402
import v6_body_scale_log  # noqa: E402
import v6_value_q8_log  # noqa: E402
import v6_value_pipeline_log  # noqa: E402
import v6_value_rsp_log  # noqa: E402
import v6_activation_carry_log  # noqa: E402
import v6_split_checkpoint_log  # noqa: E402
import v6_gate48_log  # noqa: E402
import v6_k3_stripe_log  # noqa: E402
import v6_qkv_train_log  # noqa: E402
import v6_qkv_owned_log  # noqa: E402
import v6_qkv_layer_log  # noqa: E402
import v6_qkv_context_log  # noqa: E402
import v6_logical_order_log  # noqa: E402
import haidass_acc_log  # noqa: E402
import v6_early_router_log  # noqa: E402
import haidass_acc_family_log  # noqa: E402
import haidass_acc_active_log  # noqa: E402
import haidass_qkv_reuse_log  # noqa: E402
import haidass_row_pair_log  # noqa: E402
import haidass_gate_sweep_log  # noqa: E402
import haidass_consecutive_gate_log  # noqa: E402
import haidass_pi_reissue_log  # noqa: E402
import haidass_vocab_window_log  # noqa: E402
import haidass_vocab_pipeline_log  # noqa: E402
import haidass_vocab_sum_log  # noqa: E402
import haidass_h6_window_log  # noqa: E402
import v6_head_stream_log  # noqa: E402
import v6_head_signed_stream_log  # noqa: E402
import v6_head_sd_log  # noqa: E402
import tinybrain_inventory_log  # noqa: E402
import tinybrain_q4_bands_log
import tinybrain_fast_close_log
import tinybrain_sd_trace_log
import tinybrain_token_trace_log
import tinybrain_staging_log  # noqa: E402
import tinybrain_answer_log  # noqa: E402
import q8_window_log  # noqa: E402
import q8_handoff_log  # noqa: E402
import q8_issue_log  # noqa: E402

# The terminal includes the free reply length and observed Count values.
ANSWER_ENDS = {
    "tinybrain-answer": tinybrain_answer_log.END_PREFIX,
    "tinybrain-answer-fast": tinybrain_answer_log.FAST_END_PREFIX,
    "tinybrain-answer-q4": tinybrain_answer_log.Q4_END_PREFIX,
    "tinybrain-answer-overlap": tinybrain_answer_log.OVERLAP_END_PREFIX,
    "tinybrain-answer-serial": tinybrain_answer_log.SERIAL_END_PREFIX,
    "tinybrain-sd-trace": tinybrain_sd_trace_log.END_PREFIX,
    "tinybrain-token-trace": tinybrain_token_trace_log.END_PREFIX,
}

AFFINE_USB_END = "TBAQ,IDLE,sp=0x00000003,idle=1,bad=0"

CHECKPOINTS = {
    "v6-grouped-checkpoint": ("V6GP", "v6_grouped_checkpoint_log", "check_receipt.py"),
    "v6-output-checkpoint": ("V6OP", "v6_output_checkpoint_log", "output/check_receipt.py"),
}

TERMINALS = {
    "tinybrain-q4-issue": "TBQI,END,cases=8,bad=0,drain=1,aux=1,resets=0",
    "tinybrain-sd-probe": "TBZP,END,rate=1,mask=255,drain=1,release=1",
    "tinybrain-sd-concurrent": "TBZC,END,phase=4,drain=1,release=1",
    "tinybrain-sd-sizes": "TBZS,END,phase=4,drain=1,release=1",
    "tinybrain-sd-edges": "TBZE,END,phase=4,drain=1,release=1",
    "tinybrain-sd-fresh": "TBZF,END,phase=4,drain=1,release=1",
    "tinybrain-sd-lean": "TBZN,END,phase=4,drain=1,release=1",
    "tinybrain-sd-bands": "TBZB,END,phase=4,drain=1,release=1",
    "tinybrain-sd-gap": "TBZG,END,phase=4,drain=1,release=1",
    "tinybrain-affine-usb": AFFINE_USB_END,
    "tinybrain-packed-timed": "TBPT,END,cases=18,runs=5,bad=0,drain=1",
    "tinybrain-packed-overlap": "TBPO,END,cases=18,runs=4,bad=0,drain=1",
    "tinybrain-packed-dependent": "TBPD,END,cases=4,runs=4,bad=0,drain=1",
    "tinybrain-packed-cache": "TBCI,END,cases=8,runs=4,bad=0,drain=1",
    "tinybrain-packed-control": "TBCT,END,cases=8,runs=8,bad=0,drain=1",
    "tinybrain-packed-rate": "TBR4,END,cases=8,runs=8,bad=0,drain=1",
    "tinybrain-packed-waits": "TBWS,END,cases=18,runs=5,bad=0,drain=1",
    "tinybrain-packed-gate": "TBGE,END,cases=4,runs=8,bad=0,drain=1",
    "tinybrain-packed-prepare": "TBAP,END,cases=2,runs=4,bad=0,drain=1",
    "tinybrain-sync-gate": "TBSG,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-head": "TBSH,END,cases=8,runs=4,bad=0,drain=1",
    "tinybrain-sync-value": "TBSV,END,cases=4,runs=4,bad=0,drain=1",
    "tinybrain-sync-down": "TBSD,END,cases=12,runs=4,bad=0,drain=1",
    "tinybrain-sync-expert": "TBSE,END,cases=28,runs=4,bad=0,drain=1",
    "tinybrain-sync-trim": "TBST,END,cases=28,runs=8,bad=0,drain=1",
    "tinybrain-sync-select": "TBSC,END,cases=28,runs=8,bad=0,drain=1",
    "tinybrain-sync-fanout": "TBFO,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-reacquire": "TBRA,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-profile": "TBGP,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-order": "TBGO,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-pairs": "TBGI,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-fold": "TBGF,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-landing": "TBGL,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-bound": "TBLB,END,cases=64,runs=4,bad=0,drain=1",
    "tinybrain-sync-direct": "TBLD,END,cases=64,runs=4,bad=0,drain=1",
    "tinybrain-sync-weights": "TBLW,END,cases=64,runs=4,bad=0,drain=1",
    "tinybrain-staged-gate": "TBLP,END,sectors=56,bytes=28416,rows=64,bad=0,drain=1,release=1",
    "tinybrain-staged-share": "TBLQ,END,runs=4,sectors=56,bytes=28416,rows=64,bad=0,drain=1,release=1",
    "tinybrain-staged-use": "TBLU,END,runs=4,sectors=56,bytes=28416,rows=64,bad=0,drain=1,release=1",
    "tinybrain-staged-pair": "TBLV,END,runs=4,sectors=112,bytes=56832,rows=128,bad=0,drain=1,release=1",
    "tinybrain-staged-native": "TBNV,END,prompt=23,steps=1,bad=0,drain=1,release=1",
    "tinybrain-staged-direct": "TBND,END,prompt=23,steps=1,bad=0,drain=1,release=1",
    "tinybrain-staged-mixed": "TBMG,END,prompt=23,steps=1,bad=0,drain=1,release=1",
    "tinybrain-staged-mixed-direct": "TBMD,END,prompt=23,steps=1,bad=0,drain=1,release=1",
    "tinybrain-staged-mixed-trace": "TBMT,END,prompt=23,steps=1,bad=0,drain=1,release=1",
    "tinybrain-staged-mixed-head": "TBMH,END,prompt=23,steps=1,bad=0,drain=1,release=1",
    "tinybrain-staged-mixed-all": "TBMA,END,prompt=23,steps=1,bad=0,drain=1,release=1",
    "tinybrain-staged-route": "TBJR,END,prompt=23,steps=1,bad=0,drain=1,release=1",
    "tinybrain-sync-router": "TBLR,END,cases=24,runs=4,bad=0,drain=1",
    "tinybrain-sync-lease": "TBGC,END,cases=16,runs=4,bad=0,drain=1",
    "tinybrain-sync-swiglu": "TBSW,END,cases=4,runs=4,bad=0,drain=1",
    "tinybrain-packed-expert": "TBEX,END,cases=29,runs=8,bad=0,drain=1",
    "tinybrain-packed-expert-half": "TBES,END,cases=29,runs=8,bad=0,drain=1",
    "tinybrain-packed-expert-cache": "TBXI,END,cases=29,runs=8,bad=0,drain=1",
    "tinybrain-packed-expert-half-cache": "TBSI,END,cases=29,runs=8,bad=0,drain=1",
    "tinybrain-packed-max": "TBMX,END,cases=8,runs=8,bad=0,drain=1",
    "tinybrain-packed-attention-timed": "TBAT,END,cases=2,runs=4,bad=0,drain=1",
    "tinybrain-cpu-core": "TBCC,END,cases=13,runs=5,bad=0,drain=1",
    "tinybrain-cpu-live": "TBCL,END,cases=9,runs=5,bad=0,drain=1",
    "tinybrain-pi-tight": "V6PT,END,mode=boot,cases=32,errors=0,restored=1",
    "tinybrain-pi-packed": "V6PK,END,mode=boot,cases=32,errors=0,restored=1",
    **{name: f"{tag},END,mode=boot,cases=10,errors=0,restored=1"
       for name, (tag, _, _) in CHECKPOINTS.items()},
    "tinybrain-fast-close": tinybrain_fast_close_log.END_PREFIX,
    "tinybrain-q4-bands": tinybrain_q4_bands_log.END,
    "tinybrain-inventory": tinybrain_inventory_log.TERMINALS[0],
    "tinybrain-paths": tinybrain_inventory_log.TERMINALS[0],
    "tinybrain-staging": tinybrain_staging_log.END,
    "tinybrain-stage-fast": tinybrain_staging_log.FAST_END,
    **ANSWER_ENDS,
    "joint": sc64_joint_log.END,
    "pi-placement": sc64_placement_log.END,
    "pi-scanout": sc64_placement_log.END,
    "pi-wide": sc64_wide_log.END,
    "pi-combine": sc64_combine_log.END,
    "pi-crossing": sc64_crossing_log.END,
    "pi-issue": sc64_issue_log.END,
    "sol5-submit": sol5_submit_log.END,
    "v6-attention": v6_attention_log.END,
    "v6-attention-append": v6_attention_append_log.END,
    "v6-attention-tiles": v6_attention_append_log.TILES_END,
    "v6-position-append": v6_position_append_log.END,
    "v6-consumer": v6_consumer_log.END,
    "v6-consumer-pi": v6_consumer_pi_log.END,
    "v6-consumer-count": v6_consumer_pi_log.COUNT_END,
    "v6-consumer-stream": v6_consumer_stream_log.END,
    "v6-bank-pi": v6_bank_pi_log.END,
    "v6-activation-carry": v6_activation_carry_log.END,
    "v6-split-checkpoint": v6_split_checkpoint_log.END,
    "v6-gate48": v6_gate48_log.END,
    "v6-k3-stripe": v6_k3_stripe_log.END,
    "v6-k3-color": v6_k3_stripe_log.COLOR_END,
    "v6-qkv-train": v6_qkv_train_log.END,
    "v6-qkv-train-scheduled": v6_qkv_train_log.SCHEDULED_END,
    "v6-qkv-owned": v6_qkv_owned_log.END,
    "v6-qkv-layer": v6_qkv_layer_log.END,
    "v6-qkv-wide": v6_qkv_layer_log.WIDE_END,
    "v6-qkv-reduce": v6_qkv_layer_log.REDUCE_END,
    "v6-qkv-context": v6_qkv_context_log.END,
    "v6-qkv-distribution": v6_qkv_context_log.DISTRIBUTION_END,
    "v6-qkv-concurrent": v6_qkv_layer_log.CONCURRENT_END,
    "v6-logical-order": v6_logical_order_log.END,
    "v6-rank-transition": v6_logical_order_log.RT_END,
    "v6-scale-real": v6_scale_real_log.END,
    "v6-prefill-pair": v6_prefill_pair_log.END,
    "v6-signed-pi": v6_signed_pi_log.END,
    "v6-head-pipeline": v6_head_pipeline_log.END,
    "v6-body-scale": v6_body_scale_log.END,
    "v6-value-q8": v6_value_q8_log.END,
    "v6-value-multi": v6_value_q8_log.MULTI_END,
    "v6-value-decode": v6_value_q8_log.DECODE_END,
    "v6-value-ordered": v6_value_q8_log.ORDERED_END,
    "v6-value-block": v6_value_q8_log.BLOCK_END,
    "v6-value-exact32": v6_value_q8_log.EXACT32_END,
    "v6-value-prompt": v6_value_q8_log.PROMPT_END,
    "v6-value-exact-pair": v6_value_q8_log.PAIR_END,
    "v6-value-pipeline": v6_value_pipeline_log.END,
    "v6-value-rsp": v6_value_rsp_log.END,
    "v6-value-a12": v6_value_rsp_log.A12_END,
    "haidass-acc": haidass_acc_log.END,
    "v6-early-router": v6_early_router_log.END,
    "v6-router-layout": v6_early_router_log.LAYOUT_END,
    "v6-router-hint": v6_early_router_log.HINT_END,
    "v6-hint-landing": v6_early_router_log.LANDING_END,
    "haidass-acc-family": haidass_acc_family_log.END,
    "haidass-acc-active": haidass_acc_active_log.END,
    "haidass-prefix-row": haidass_acc_active_log.ROW_END,
    "haidass-prefix-panel": haidass_acc_active_log.PANEL_END,
    "haidass-qkv-reuse": haidass_qkv_reuse_log.END,
    "haidass-row-pair": haidass_row_pair_log.END,
    "haidass-pair-active": haidass_row_pair_log.ACTIVE_END,
    "haidass-gate-sweep": haidass_gate_sweep_log.END,
    "haidass-consecutive-gate": haidass_consecutive_gate_log.END,
    "haidass-pi-reissue": haidass_pi_reissue_log.END,
    "haidass-vocab-window": haidass_vocab_window_log.END,
    "haidass-vocab-pipeline": haidass_vocab_pipeline_log.END,
    "haidass-vocab-sum": haidass_vocab_sum_log.END,
    "haidass-h6-window": haidass_h6_window_log.END,
    "v6-head-stream": v6_head_stream_log.END,
    "v6-head-signed-stream": v6_head_signed_stream_log.END,
    "v6-head-sd": v6_head_sd_log.END,
    "v6-head-bounded": v6_head_stream_log.END,
    "v6-head-scales": v6_head_stream_log.SCALES_END,
    "v6-head-dual": v6_head_stream_log.DUAL_END,
    "issue": q8_issue_log.END,
    "packet": q8_issue_log.END,
    "pack": "Q8,END,pass=1,errors=0",  # Offline comparison only.
    "reduce": "Q8,END,pass=1,errors=0",
    "padded": "Q8,END,pass=1,errors=0",
    "break": "Q8,END,pass=1,errors=0",
    "select": "Q8_SELECT,END,bands=250,rows_per_band=128,errors=0",
    "pi": q8_pi_log.END,
    "phase": q8_pi_log.PHASE_END,
    "mixed": q8_pi_log.PHASE_END,
    "anchor": q8_pi_log.PHASE_END,
    "dither": q8_pi_log.PHASE_END,
    "holdout": q8_pi_log.PHASE_END,
    "sd": q8_sd_log.END,
    "cadence": q8_sd_log.CADENCE_END,
    "consumer": q8_sd_log.END,
    "volume": q8_sd_log.CADENCE_END,
    "join": q8_sd_log.JOIN_END,
    "engine": q8_sd_log.CADENCE_END,
    "stream": q8_sd_stream.END,
    "pace": q8_sd_stream.END,
    "extent": q8_sd_log.CADENCE_END,
    "window": q8_sd_log.WINDOW_END,
    "sd-rsp": q8_sd_log.JOIN_END,
    "sd-look": q8_sd_log.JOIN_END,
    "sd-watch": q8_sd_log.END,
    "sd-scan": q8_sd_log.END,
    "sd-retire": q8_sd_log.RETIRE_END,
    "sd-cache": q8_sd_log.JOIN_END,
    "sd-duo": q8_sd_duo.END,
    "sd-slice": q8_sd_log.JOIN_END,
    "sd-gated": q8_sd_log.JOIN_END,
    "sd-gated-watch": q8_sd_log.END,
    "sd-place": q8_sd_log.JOIN_END,
    "sd-cross": q8_sd_log.JOIN_END,
    "sd-factor": q8_sd_log.END,
    "sd-order": q8_sd_log.JOIN_END,
    "sd-gated-look": q8_sd_log.JOIN_END,
    "sd-gated-look-watch": q8_sd_log.END,
    "sd-tail-release": q8_sd_duo.END,
    "sd-bridge": q8_sd_log.JOIN_END,
    "sd-mid": q8_sd_log.JOIN_END,
    "sd-chain": q8_sd_log.JOIN_END,
    "sd-chain-watch": q8_sd_log.END,
    "sd-chain-slots": q8_sd_log.JOIN_END,
    "sd-chain-length": q8_sd_log.END,
    "sd-chain-tile": q8_sd_log.JOIN_END,
    "sd-chain-tile-watch": q8_sd_log.END,
    "sd-chain-probe": q8_sd_duo.END,
    "sd-chain-hot": q8_sd_log.JOIN_END,
    "sd-chain-partition": q8_sd_duo.END,
    "sd-chain-phase": q8_sd_log.END,
    "sd-chain-distinct": q8_sd_log.JOIN_END,
    "sd-chain-balance": q8_sd_duo.BALANCE_END,
    "sd-chain-resident": q8_sd_log.JOIN_END,
    "sd-chain-prefix": q8_sd_log.JOIN_END,
    "sd-handoff": q8_handoff_log.TERMINAL,
    "sd-rank": q8_handoff_log.RANK_END,
    "sd-rank-watch": q8_handoff_log.WATCH_END,
    "sd-depth": q8_handoff_log.DEPTH_END,
    "sd-long": q8_handoff_log.DEPTH_END,
    "sd-choice": q8_handoff_log.DEPTH_END,
    "sd-range": q8_handoff_log.DEPTH_END,
    "sd-table": q8_handoff_log.DEPTH_END,
    "sd-chain-resident-watch": q8_sd_log.END,
    "sd-chain-all-hot": q8_sd_log.JOIN_END,
    "sd-restart": q8_sd_log.CADENCE_END,
    "sd-phase": q8_sd_restart.PHASE_END,
    "sd-phase-cross": q8_sd_restart.CROSS_END,
    "sd-phase-split": q8_sd_restart.PHASE_END,
    "sd-phase-holdout": q8_sd_restart.HOLDOUT_END,
    "sd-live": q8_sd_log.JOIN_END,
    "sd-resident": q8_sd_log.JOIN_END,
    "pipe": q8_pipe_log.END,
    "tuned": q8_pipe_log.END,
    "dense": q8_pipe_log.END,
    "checkpoint": q8_pipe_log.END,
    "checkpoint-text": q8_pipe_log.END,
    "period": q8_pipe_log.END,
    "period-tile": q8_pipe_log.END,
    "period-tile-clear": q8_pipe_log.END,
    "period-tile-lean": q8_pipe_log.END,
    "period-resident": q8_pipe_log.END,
    "full-head": q8_pipe_log.END,
    "full-resident": q8_pipe_log.END,
    "full-packet": q8_pipe_log.END,
    "packet-retry": q8_pipe_log.END,
    "packet-layout": q8_pipe_log.END,
    "packet-path": q8_pipe_log.END,
    "packet-scope": q8_pipe_log.END,
    "packet-fixed": q8_pipe_log.END,
    "pi-projection": q8_pipe_log.END,
    "pi-scatter": q8_pipe_log.END,
    "head-sd": q8_pipe_log.END,
    "head-banks": q8_pipe_log.END,
    "pi-window": q8_pipe_log.END,
    "pi-vi": q8_pipe_log.END,
    "pi-origin": q8_pipe_log.END,
    "pi-far": q8_pipe_log.END,
    "pi-feedback": q8_pipe_log.END,
    "pi-priced": q8_pipe_log.END,
    "idle": "SAVE_DMA_COMPLETE,DONE",
}
PREFIXES = ("V6GP,", "V6OP,", "V6PT,", "V6PK,", "TBPT,", "TBPO,", "TBPD,", "TBCI,", "TBCT,", "TBR4,", "TBWS,", "TBGE,", "TBAP,", "TBSG,", "TBSH,", "TBSV,", "TBSD,", "TBSE,", "TBST,", "TBSC,", "TBFO,", "TBRA,", "TBSW,", "TBEX,", "TBES,", "TBXI,", "TBSI,", "TBMX,", "TBAT,", "TBCC,", "TBCL,",
            tinybrain_token_trace_log.PREFIX, tinybrain_fast_close_log.PREFIX, tinybrain_sd_trace_log.PREFIX, tinybrain_q4_bands_log.PREFIX, tinybrain_inventory_log.PREFIX, tinybrain_staging_log.PREFIX,
            tinybrain_staging_log.FAST_PREFIX, tinybrain_answer_log.OVERLAP_PREFIX,
            tinybrain_answer_log.SERIAL_PREFIX, tinybrain_answer_log.Q4_PREFIX, tinybrain_answer_log.PREFIX, tinybrain_answer_log.FAST_PREFIX,
            "Q8,", "Q8_SELECT,", "Q8PI,", "Q8PIPE,", "Q8SCOPE,", "TRC,", "TE ", "MARK,",
            "PI,", "SDOV,", "MIX,", "PROJ,", "JOINT,", "PLACE,", "WIDE,", "COMB,", "CROSS,", "ISSUE,",
            "SUBMIT,", "ATTN,", "V6KA,", "V6KT,", "V6PA,", "V6C,", "V6P,", "V6S,", "V6H,", "V6HS,", "V6HD,",
            "V6B,", "V6Q,", "V6M,", "V6X,", "V6HP,", "V6D,",
            "V6V,", "V6U,", "V6Z,", "V6Y,", "V6VB,", "V6X32,", "V6VT,", "V6XP,", "V6VP,", "V6R,", "V6A,",
            "V6AD,", "V6CP,", "HAC,", "V6E,", "V6L,", "V6J,", "V6HL,", "V6LO,", "V6RT,", "V6KV,", "V6KC,",
            "V6QT,", "V6QTS,", "V6QO,", "V6QL,", "V6QW,", "V6QR,", "V6QX,", "V6QD,", "V6QC,", "V6G48,",
            "HAF,", "HAP,", "HPR,", "HPN,", "HQR,", "HRP,", "HRA,", "HGS,", "HCG,", "HPI,", "HVW,", "HVP,", "HVS,",
            haidass_h6_window_log.PREFIX)
FAULTS = ("T64BENCH,CRASH", "TENSOR64 CPU EXCEPTION", "RSP EXCEPTION",
          "T64BENCH,ASSERT", "CRASH_AUTO_REBOOT")
CHECKS = (
    ("all_ties", 0, 1, "00000000", 1),
    ("cross_band_ties", 127, 128, "00000000", 1),
    ("demote_earlier", 31999, 127, "3f800000", 0),
    ("signed_zero_ties", 0, 1, "80000000", 1),
    ("below_cutoff", 0, 1, "3d4ccccc", 1),
    ("above_cutoff", 0, 1, "3d4cccce", 0),
    ("scrambled", 31901, 128, "3d4ccccd", 1),
    ("ascending", 31999, 31998, "3a800000", 1),
)


RESIDENT_B10_TAGS = {
    "tinybrain-staged-resident-b10": "TB10",
    "tinybrain-staged-resident-b10-frequency": "TBF0",
}

DOWN_AHEAD_TAGS = {
    "tinybrain-down-active": "TBDH",
    "tinybrain-down-serial": "TBDG",
}

HEAD_PI_TAGS = {
    "tinybrain-head-pi-active": "TBPH",
    "tinybrain-head-pi-serial": "TBPG",
}

JOINT_FILL_TAGS = {
    "tinybrain-joint-fill": "TBJF",
    "tinybrain-joint-exchange": "TBJE",
}

JOINT_B10_TAGS = {
    "tinybrain-joint-b10-fixed": "TBJK",
    "tinybrain-joint-b10-early": "TBJZ",
    "tinybrain-joint-b10-moved": "TBJM",
}

JOINT_ATTENTION_TAGS = {
    "tinybrain-joint-attention-active": "TBJA",
    "tinybrain-joint-attention-serial": "TBJQ",
    "tinybrain-joint-precision-control": "TBJA",
    "tinybrain-joint-precision-selected": "TBJA",
}

JOINT_ADDRESS_CLOCK = {
    "tinybrain-joint-address-clock-control": ("TBX0", "tbx029"),
    "tinybrain-joint-address-clock-selected": ("TBX1", "tbx129"),
}

ROLLING_CACHE_TAGS = {
    "tinybrain-rolling-range": "TBKR",
    "tinybrain-rolling-scale": "TBKS",
}

JOINT_RING_TAGS = {
    "tinybrain-joint-ring-serial": "TBRE",
    "tinybrain-joint-ring-rolling": "TBRW",
    **ROLLING_CACHE_TAGS,
}

JOINT_RING_PI_TAGS = {
    "tinybrain-joint-ring-pi-control": "TBR0",
    "tinybrain-joint-ring-pi-early": "TBR1",
}

JOINT_MIXED_ISSUE_TAGS = {
    "tinybrain-joint-mixed-issue-control": "TBMC",
    "tinybrain-joint-mixed-issue-selected": "TBMS",
}

JOINT_SESSION_TAGS = {"tinybrain-joint-session": "TBML"}
JOINT_DECISION_LANDINGS = {
    "tinybrain-joint-decision-single": 1,
    "tinybrain-joint-decision-two": 2,
}
JOINT_DECISION_OFFSETS = {
    "tinybrain-joint-decision-domain-280": 0x280,
    "tinybrain-joint-decision-domain-700": 0x700,
}
JOINT_DECISION_LANDINGS.update(dict.fromkeys(JOINT_DECISION_OFFSETS, 2))
JOINT_WHOLE_V6_FIXTURE = "tinybrain-joint-whole-v6"
JOINT_WHOLE_V6_COLD_FIXTURE = "tinybrain-joint-whole-v6-cold"
JOINT_WHOLE_V6_STRICT_FIXTURE = "tinybrain-joint-whole-v6-strict"
JOINT_WHOLE_V6_SPLIT_FIXTURE = "tinybrain-joint-whole-v6-split"
JOINT_WHOLE_V6_REBOUND_FIXTURE = "tinybrain-joint-whole-v6-rebound"
JOINT_WHOLE_V6_OBSERVED_FIXTURE = "tinybrain-joint-whole-v6-observed"
JOINT_WHOLE_V6_LOOKAHEAD_FIXTURE = "tinybrain-joint-whole-v6-lookahead"
JOINT_WHOLE_V6_QI_FIXTURE = "tinybrain-joint-whole-v6-qi"
JOINT_WHOLE_V6_SD_FIXTURE = "tinybrain-joint-whole-v6-sd"
JOINT_WHOLE_V6_BOTH_FIXTURE = "tinybrain-joint-whole-v6-both"
JOINT_WHOLE_V6_COST_FIXTURE = "tinybrain-joint-whole-v6-cost"
JOINT_WHOLE_V6_EVENTS_FIXTURE = "tinybrain-joint-whole-v6-events"
JOINT_WHOLE_V6_EVENTS_WIDE_FIXTURE = "tinybrain-joint-whole-v6-events-wide"
JOINT_WHOLE_V6_Q6D_EVENTS_FIXTURE = "tinybrain-joint-whole-v6-q6d-events"
JOINT_WHOLE_V6_QUEUE_EVENTS_FIXTURES = (
    "tinybrain-joint-whole-v6-q6dqueue4-events",
    "tinybrain-joint-whole-v6-q6dqueue8-events",
    "tinybrain-joint-whole-v6-q6dfold27-four",
    "tinybrain-joint-whole-v6-q6dfold27-eight",
    "tinybrain-joint-whole-v6-q4wqueue4-events",
    "tinybrain-joint-whole-v6-q4wqueue8-events",
)
JOINT_WHOLE_V6_Q6D_CONTROL_EVENTS_FIXTURE = "tinybrain-joint-whole-v6-q6d-control-events"
JOINT_WHOLE_V6_TOKEN_COST_FIXTURES = ("tinybrain-joint-whole-v6-token-costctl",
                                    "tinybrain-joint-whole-v6-token-costpartial")
JOINT_WHOLE_V6_CONTROLLER_COST_FIXTURE = "tinybrain-joint-whole-v6-controller-cost"
JOINT_WHOLE_V6_CONTROLLER_PAIR_FIXTURE = "tinybrain-joint-whole-v6-controller-pair"
JOINT_WHOLE_V6_VO_B10_FIXTURE = "tinybrain-joint-whole-v6-token-vo-b10"
JOINT_WHOLE_V6_RETENTION_B10_FIXTURES = ("tinybrain-joint-whole-v6-b10-retain32",
                                        "tinybrain-joint-whole-v6-b10-retain48",
                                        "tinybrain-joint-whole-v6-b10-common32",
                                        "tinybrain-joint-whole-v6-b10-common48")
JOINT_WHOLE_V6_VO_B10_OFF_FIXTURE = "tinybrain-joint-whole-v6-token-vo-b10-off"
JOINT_WHOLE_V6_CONTROLLER_PAIR_ROM = "05e3e0ef590e46cef768960a8bc13c0bbd0735874fc683aa7a9a5df7e5e49af2"
JOINT_WHOLE_V6_PROMPT33_FIXTURES = ("tinybrain-joint-whole-v6-prompt33-first1",
                                   "tinybrain-joint-whole-v6-prompt33-first32",
                                   "tinybrain-joint-whole-v6-prompt33-word1",
                                   "tinybrain-joint-whole-v6-prompt33-word16",
                                   "tinybrain-joint-whole-v6-prompt33-word32",
                                   "tinybrain-prompt33-ready16",
                                   "tinybrain-prompt33-ready32",
                                   "tinybrain-prompt33-totals16",
                                   "tinybrain-prompt33-totals32")
AP_MODES = {"tinybrain-q6d-apcpu": 0, "tinybrain-q6d-aprsp": 1}
QW_HANDOFF_LANDINGS = {
    "tinybrain-qw-handoff-700": (0x80322CC0, 0x8009EF00),
    "tinybrain-qw-handoff-zero": (0x80322CC0, 0x8009E800),
}
JOINT_WHOLE_V6_OBSERVATION_FIXTURES = (JOINT_WHOLE_V6_OBSERVED_FIXTURE,
                                       *AP_MODES,
                                       JOINT_WHOLE_V6_LOOKAHEAD_FIXTURE,
                                       JOINT_WHOLE_V6_QI_FIXTURE,
                                       JOINT_WHOLE_V6_SD_FIXTURE,
                                       JOINT_WHOLE_V6_BOTH_FIXTURE,
                                       "tinybrain-joint-whole-v6-bank2",
                                       "tinybrain-joint-whole-v6-q6sched",
                                       "tinybrain-joint-whole-v6-phase800",
                                       "tinybrain-joint-whole-v6-sdwait",
                                       "tinybrain-joint-whole-v6-q6equal",
                                       "tinybrain-joint-whole-v6-imem-dma",
                                       "tinybrain-joint-whole-v6-imem-pair",
                                       "tinybrain-joint-whole-v6-qi-pair",
                                       "tinybrain-joint-whole-v6-q4w",
                                       "tinybrain-joint-whole-v6-q6d",
                                       "tinybrain-joint-whole-v6-q6d-control",
                                       "tinybrain-joint-whole-v6-full-pair",
                                       "tinybrain-joint-whole-v6-token-control",
                                       "tinybrain-joint-whole-v6-token-rebind",
                                       "tinybrain-joint-whole-v6-token-matrixctl",
                                       "tinybrain-joint-whole-v6-token-matrix",
                                       "tinybrain-joint-whole-v6-token-voctl",
                                       "tinybrain-joint-whole-v6-token-vo",
                                       "tinybrain-joint-whole-v6-token-vo-off",
                                       JOINT_WHOLE_V6_VO_B10_FIXTURE,
                                       JOINT_WHOLE_V6_VO_B10_OFF_FIXTURE,
                                       *JOINT_WHOLE_V6_RETENTION_B10_FIXTURES,
                                       "tinybrain-joint-whole-v6-b18-common32",
                                       "tinybrain-joint-whole-v6-b18-common48",
                                       "tinybrain-joint-whole-v6-token-bankctl",
                                       "tinybrain-joint-whole-v6-token-bank",
                                       "tinybrain-joint-whole-v6-token-fourctl",
                                       "tinybrain-joint-whole-v6-token-four",
                                       "tinybrain-joint-whole-v6-token-sdctl",
                                       "tinybrain-joint-whole-v6-token-sdplan",
                                       "tinybrain-joint-whole-v6-token-partial",
                                       "tinybrain-joint-whole-v6-queue4",
                                       "tinybrain-joint-whole-v6-queue8",
                                       "tinybrain-joint-whole-v6-queuepair4",
                                       "tinybrain-joint-whole-v6-queuepair8",
                                       "tinybrain-joint-whole-v6-q6dqueue4",
                                       "tinybrain-joint-whole-v6-q6dqueue8",
                                       "tinybrain-joint-whole-v6-q6dfull4",
                                       *QW_HANDOFF_LANDINGS,
                                       "tinybrain-router-prefill-active",
                                       "tinybrain-router-prefill-control",
                                       "tinybrain-router-choice-b10-cpu",
                                       "tinybrain-router-choice-b10-selected",
                                       "tinybrain-router-choice-b10-auto",
                                       "tinybrain-router-b10-copy",
                                       "tinybrain-router-b10-view",
                                       "tinybrain-router-b10-conflict",
                                       "tinybrain-router-b10-clear",
                                       "tinybrain-router-b10-prior32",
                                       "tinybrain-router-b10-prior33",
                                       "tinybrain-router-choice-b18-cpu",
                                       "tinybrain-router-choice-b18-selected",
                                       "tinybrain-router-choice-fold-cpu",
                                       "tinybrain-router-choice-fold-selected",
                                       "tinybrain-router-prep-cpu",
                                       "tinybrain-router-prep-selected",
                                       "tinybrain-router-prep-make",
                                       "tinybrain-router-prep-op6",
                                       "tinybrain-router-prep-cross",
                                       "tinybrain-router-prep-cross-off",
                                       "tinybrain-router-prep-dual",
                                       "tinybrain-sw-placement-conflict2",
                                       "tinybrain-sw-placement-clear2",
                                       "tinybrain-router-prep-copy",
                                       "tinybrain-router-prep-view",
                                       "tinybrain-router-prep-view-dual",
                                       "tinybrain-router-prep-view-down",
                                       "tinybrain-router-prep-view-down-cpu",
                                       "tinybrain-router-ordinary-view",
                                       "tinybrain-router-ordinary-copy",
                                       "tinybrain-router-b18-conflict",
                                       "tinybrain-router-b18-clear",
                                       "tinybrain-router-b18-hold460",
                                       "tinybrain-router-b18-loop340",
                                       "tinybrain-router-b18-loop440",
                                       "tinybrain-router-b18-empty540",
                                       "tinybrain-router-b18-early800",
                                       "tinybrain-router-b18-rh048",
                                       "tinybrain-router-b18-rh108",
                                       "tinybrain-router-b18-jv000",
                                       "tinybrain-router-q6h-ordinary",
                                       "tinybrain-router-q6h-resident",
                                       "tinybrain-joint-whole-v6-q6d-b42",
                                       "tinybrain-joint-whole-v6-q6d-b42-probe",
                                       "tinybrain-joint-whole-v6-q6d-b42-head",
                                       "tinybrain-joint-whole-v6-q6d-b42-clock",
                                       "tinybrain-joint-whole-v6-q6d-b50",
                                       "tinybrain-joint-whole-v6-q6d-b50-serial-head",
                                       "tinybrain-joint-whole-v6-q6d-b50-dense-view",
                                       "tinybrain-joint-whole-v6-q6d-b50-dense-keep",
                                       "tinybrain-router-b18-early0",
                                       "tinybrain-router-b18-serial700",
                                       "tinybrain-router-b18-serial0",
                                       "tinybrain-router-first-down",
                                       "tinybrain-router-first-down-cpu",
                                       "tinybrain-router-gate-shadow",
                                       "tinybrain-router-gate-cpu",
                                       "tinybrain-router-gate-rsp",
                                       "tinybrain-router-prep-profile",
                                       "tinybrain-router-prep-attn6",
                                       "tinybrain-router-prep-pi6",
                                       "tinybrain-router-prep-pack6",
                                       "tinybrain-joint-whole-v6-q6dfull8",
                                       "tinybrain-joint-whole-v6-q6dshift0",
                                       "tinybrain-joint-whole-v6-q6dshift128",
                                       "tinybrain-joint-whole-v6-q6dt5x8",
                                       "tinybrain-joint-whole-v6-q6dt5x16",
                                       "tinybrain-joint-whole-v6-q6dt4-base",
                                       "tinybrain-joint-whole-v6-q6dt4-attn",
                                       "tinybrain-joint-whole-v6-q6dt4-expert",
                                       "tinybrain-joint-whole-v6-q6dt4-both",
                                       "tinybrain-joint-whole-v6-q6dv-a",
                                       "tinybrain-joint-whole-v6-q6dv-b",
                                       "tinybrain-joint-whole-v6-q6dv-c",
                                       "tinybrain-joint-whole-v6-q6dvc-base",
                                       "tinybrain-joint-whole-v6-q6dvc-both",
                                       "tinybrain-joint-whole-v6-choosev-full",
                                       "tinybrain-joint-whole-v6-choosev-limited",
                                       "tinybrain-joint-whole-v6-choosev-arenaf",
                                       "tinybrain-joint-whole-v6-choosev-arenap",
                                       *JOINT_WHOLE_V6_PROMPT33_FIXTURES,
                                       "tinybrain-joint-whole-v6-bank3")
JOINT_WHOLE_V6_FIXTURES = (JOINT_WHOLE_V6_FIXTURE, JOINT_WHOLE_V6_COLD_FIXTURE,
                           JOINT_WHOLE_V6_STRICT_FIXTURE)
JOINT_STAGE_AUX_TAGS = (JOINT_MIXED_ISSUE_TAGS | JOINT_SESSION_TAGS
                        | dict.fromkeys(JOINT_DECISION_LANDINGS, "TBDL")
                        | dict.fromkeys(JOINT_WHOLE_V6_FIXTURES, "TBDL")
                        | dict.fromkeys((JOINT_WHOLE_V6_SPLIT_FIXTURE,
                                         JOINT_WHOLE_V6_REBOUND_FIXTURE,
                                         *JOINT_WHOLE_V6_OBSERVATION_FIXTURES,
                                         *JOINT_WHOLE_V6_TOKEN_COST_FIXTURES,
                                         JOINT_WHOLE_V6_EVENTS_FIXTURE,
                                         JOINT_WHOLE_V6_EVENTS_WIDE_FIXTURE,
                                         JOINT_WHOLE_V6_Q6D_EVENTS_FIXTURE,
                                         *JOINT_WHOLE_V6_QUEUE_EVENTS_FIXTURES,
                                         JOINT_WHOLE_V6_Q6D_CONTROL_EVENTS_FIXTURE,
                                         JOINT_WHOLE_V6_COST_FIXTURE,
                                         JOINT_WHOLE_V6_CONTROLLER_COST_FIXTURE,
                                         JOINT_WHOLE_V6_CONTROLLER_PAIR_FIXTURE), "TBDS"))
SD_PROBE_TAGS = {"tinybrain-sd-probe": "TBZP", "tinybrain-sd-concurrent": "TBZC",
                 "tinybrain-sd-sizes": "TBZS", "tinybrain-sd-edges": "TBZE",
                 "tinybrain-sd-fresh": "TBZF", "tinybrain-sd-lean": "TBZN", "tinybrain-sd-bands": "TBZB",
                 "tinybrain-sd-gap": "TBZG"}
JOINT_FRESH_AUX_TAGS = JOINT_STAGE_AUX_TAGS | SD_PROBE_TAGS | {"tinybrain-q4-issue": "TBQI"}

EXPERT_PI_TAGS = {
    "tinybrain-expert-pi-active": "TBXE",
    "tinybrain-expert-pi-serial": "TBXR",
}

JOINT_CACHE_TAGS = {
    "tinybrain-cache-range": "TBCK",
    "tinybrain-cache-index": "TBCX",
}

TIMED_JOINT_PAGES_TAGS = {
    "tinybrain-pages-control": "TBW2",
    "tinybrain-pages-overlap": "TBY2",
}

JOINT_PAGES_TAGS = {
    "tinybrain-joint-pages-control": "TBJW",
    "tinybrain-joint-pages-early": "TBJY",
    **TIMED_JOINT_PAGES_TAGS,
}

DOWN_PAGES_TAGS = {
    "tinybrain-down-pages-control": "TBDP",
    "tinybrain-down-pages-early": "TBDE",
}

DOWN_CACHE_TAGS = {
    "tinybrain-down-cache-range": "TBDK",
    "tinybrain-down-cache-index": "TBDX",
}

SCALE_CACHE_TAGS = {
    "tinybrain-down-cache-whole": "TBZI",
    "tinybrain-down-cache-scale": "TBZT",
}

STRIP_CACHE_TAGS = {
    "tinybrain-strip-cache-whole": "TB4I",
    "tinybrain-strip-cache-scale": "TB4T",
}

JOINT_STRIP_TAGS = {
    "tinybrain-strip-stock": "TB4C",
    "tinybrain-strip-strip": "TB4S",
}

STAGED_SERIES_TAGS = {
    "tinybrain-staged-three": "TBM3",
    "tinybrain-staged-resident": "TBRH",
    "tinybrain-staged-resident-attention": "TBRQ",
    "tinybrain-live-resident": "TBLC",
    "tinybrain-live-cold": "TBLK",
    "tinybrain-live-slots": "TBLS",
    "tinybrain-fixed-slots": "TBLF",
    "tinybrain-joint-guest": "TBJG",
    "tinybrain-joint-placement": "TBJP",
    "tinybrain-joint-homes": "TBJH",
    "tinybrain-joint-carry": "TBJC",
    **JOINT_FILL_TAGS,
    **JOINT_B10_TAGS,
    **JOINT_ATTENTION_TAGS,
    **{fixture: tag for fixture, (tag, _) in JOINT_ADDRESS_CLOCK.items()},
    **JOINT_RING_TAGS,
    **JOINT_RING_PI_TAGS,
    **JOINT_STAGE_AUX_TAGS,
    **EXPERT_PI_TAGS,
    **JOINT_CACHE_TAGS,
    **JOINT_PAGES_TAGS,
    **DOWN_PAGES_TAGS,
    **DOWN_CACHE_TAGS,
    **SCALE_CACHE_TAGS,
    **STRIP_CACHE_TAGS,
    **JOINT_STRIP_TAGS,
    "tinybrain-joint-trace": "TBJT",
    "tinybrain-ahead-active": "TBAH",
    "tinybrain-ahead-serial": "TBAS",
    **DOWN_AHEAD_TAGS,
    **HEAD_PI_TAGS,
    "tinybrain-compiled-resident": "TBLJ",
    "tinybrain-staged-resident-expert": "TBRX",
    "tinybrain-staged-resident-frequency": "TBRF",
    "tinybrain-staged-resident-sigmoid": "TBRS",
    "tinybrain-staged-resident-follow": "TBRG",
    "tinybrain-planned-resident": "TBPR",
    **RESIDENT_B10_TAGS,
}


# Guests checked by the token IDs and END line alone: tag, END line, expected
# IDS prefix. Their authors read the rest of the retained log.
_V8_FULL = ("TBDS", "TBDS,END,prompt=22,steps=7,stop=1,bad=0,drain=1,release=1",
            "TBDS,IDS,prefill=2027,steps=7,stop=1,t1=329,t2=272,t3=3339,t4=1590,t5=31920,t6=25,t7=7,")
# RSP routing and attention: its emulator run gives these nine tokens.
_V8_RSP = ("TBDS", "TBDS,END,prompt=22,steps=9,stop=1,bad=0,drain=1,release=1",
           "TBDS,IDS,prefill=2027,steps=9,stop=1,t1=329,t2=272,t3=938,t4=6299,t5=304,t6=18238,t7=31920,t8=25,t9=7,")
# The same with the activation read from a table: other tokens from the third later one on.
# Sample prompts: any prompt length, reply length and tokens; still no FAIL, bad=0, drained and released.
_V8_ANY = ("TBDS", None, None)
_V8_MATCH = ("TBDS", "TBDS,END,prompt=23,steps=3,stop=1,bad=0,drain=1,release=1",
        "TBDS,IDS,prefill=31928,steps=3,stop=1,t1=21661,t2=25,t3=7,")
_V8_ACT = (*_V8_RSP[:2],
           "TBDS,IDS,prefill=2027,steps=9,stop=1,t1=329,t2=272,t3=3339,t4=1590,t5=1368,t6=4286,t7=31920,t8=25,t9=7,")
PLAIN_GUESTS = {
    "tinybrain-full-sd100-a": _V8_FULL,
    "tinybrain-full-area-b": _V8_FULL,
    "tinybrain-full-gap-a": _V8_FULL,
    # The frozen baseline's prompt, for a matched comparison.
    "tinybrain-full-match-a": _V8_MATCH,
    "tinybrain-full-all-a": _V8_RSP,
    "tinybrain-full-ev-rsp-a": _V8_RSP,
    "tinybrain-full-land-4b": _V8_RSP,
    "tinybrain-full-fill-b": _V8_RSP,
    "tinybrain-full-act-b": _V8_ACT,
    "tinybrain-full-act-bad2": _V8_ACT,
    "tinybrain-full-fold-b": _V8_RSP,
    "tinybrain-full-loops-c": _V8_RSP,
    "tinybrain-full-hint-c": _V8_RSP,
    "tinybrain-full-wide-c": _V8_FULL,
    "tinybrain-full-early-a": _V8_FULL,
    "tinybrain-full-events": _V8_FULL,
    "tinybrain-full-pages-b": _V8_RSP,
    "tinybrain-full-quick-a": _V8_RSP,
    "tinybrain-full-quick-m": _V8_MATCH,
    "tinybrain-full-quick-ev": _V8_RSP,
    "tinybrain-full-talk-s01": _V8_ANY,
    "tinybrain-full-talk-s02": _V8_ANY,
    "tinybrain-full-talk-s03": _V8_ANY,
    "tinybrain-full-talk-s04": _V8_ANY,
    "tinybrain-full-talk-s05": _V8_ANY,
    "tinybrain-full-talk-s06": _V8_ANY,
    "tinybrain-full-talk-s07": _V8_ANY,
    "tinybrain-full-talk-s08": _V8_ANY,
    "tinybrain-full-talk-s09": _V8_ANY,
    "tinybrain-full-talk-s10": _V8_ANY,
    "tinybrain-full-talk-s11": _V8_ANY,
    "tinybrain-full-talk-s12": _V8_ANY,
    "tinybrain-full-talk-s13": _V8_ANY,
    "tinybrain-full-talk-s14": _V8_ANY,
    "tinybrain-full-talk-s15": _V8_ANY,
    "tinybrain-full-talk-s16": _V8_ANY,
    "tinybrain-full-talk-s17": _V8_ANY,
    "tinybrain-full-talk-s18": _V8_ANY,
    "tinybrain-full-talk-s19": _V8_ANY,
    "tinybrain-full-talk-s20": _V8_ANY,
    "tinybrain-full-talk-s21": _V8_ANY,
    "tinybrain-full-talk-s22": _V8_ANY,
    "tinybrain-full-talk-s23": _V8_ANY,
    "tinybrain-full-talk-s24": _V8_ANY,
    "tinybrain-full-lay-full": _V8_RSP,
    "tinybrain-full-lay-half": _V8_RSP,
    "tinybrain-full-top-d": _V8_RSP,
    "tinybrain-full-top-ev1": _V8_RSP,
    "tinybrain-full-top-m": _V8_MATCH,
    "tinybrain-full-ttalk41-s01": _V8_ANY,
    "tinybrain-full-ttalk41-s02": _V8_ANY,
    "tinybrain-full-ttalk41-s03": _V8_ANY,
    "tinybrain-full-ttalk41-s04": _V8_ANY,
    "tinybrain-full-ttalk41-s05": _V8_ANY,
    "tinybrain-full-ttalk41-s06": _V8_ANY,
    "tinybrain-full-ttalk41-s07": _V8_ANY,
    "tinybrain-full-ttalk41-s08": _V8_ANY,
    "tinybrain-full-ttalk41-s09": _V8_ANY,
    "tinybrain-full-ttalk41-s10": _V8_ANY,
    "tinybrain-full-ttalk41-s11": _V8_ANY,
    "tinybrain-full-ttalk41-s12": _V8_ANY,
    "tinybrain-full-ttalk41-s13": _V8_ANY,
    "tinybrain-full-ttalk41-s14": _V8_ANY,
    "tinybrain-full-ttalk41-s15": _V8_ANY,
    "tinybrain-full-ttalk41-s16": _V8_ANY,
    "tinybrain-full-ttalk41-s17": _V8_ANY,
    "tinybrain-full-ttalk41-s18": _V8_ANY,
    "tinybrain-full-ttalk41-s19": _V8_ANY,
    "tinybrain-full-ttalk41-s20": _V8_ANY,
    "tinybrain-full-ttalk41-s21": _V8_ANY,
    "tinybrain-full-ttalk41-s22": _V8_ANY,
    "tinybrain-full-pv-k": _V8_RSP,
    "tinybrain-full-ov-b": _V8_RSP,
    "tinybrain-full-ttalk41-s23": _V8_ANY,
    "tinybrain-full-ttalk41-s24": _V8_ANY,
    "tinybrain-full-ov41-s01": _V8_ANY,
    "tinybrain-full-ov41-s02": _V8_ANY,
    "tinybrain-full-ov41-s03": _V8_ANY,
    "tinybrain-full-ov41-s04": _V8_ANY,
    "tinybrain-full-ov41-s05": _V8_ANY,
    "tinybrain-full-ov41-s06": _V8_ANY,
    "tinybrain-full-ov41-s07": _V8_ANY,
    "tinybrain-full-ov41-s08": _V8_ANY,
    "tinybrain-full-ov41-s09": _V8_ANY,
    "tinybrain-full-ov41-s10": _V8_ANY,
    "tinybrain-full-ov41-s11": _V8_ANY,
    "tinybrain-full-ov41-s12": _V8_ANY,
    "tinybrain-full-ov41-s13": _V8_ANY,
    "tinybrain-full-ov41-s14": _V8_ANY,
    "tinybrain-full-ov41-s15": _V8_ANY,
    "tinybrain-full-ov41-s16": _V8_ANY,
    "tinybrain-full-pv41-s04": _V8_ANY,
    "tinybrain-full-tr-a": _V8_RSP,
    "tinybrain-full-ov41-s17": _V8_ANY,
    "tinybrain-full-ov41-s18": _V8_ANY,
    "tinybrain-full-tr-d": _V8_RSP,
    "tinybrain-full-to-a": _V8_RSP,
    "tinybrain-full-ov41-s19": _V8_ANY,
    "tinybrain-full-ov41-s20": _V8_ANY,
    "tinybrain-full-mid-a": _V8_RSP,
    "tinybrain-full-ov41-s21": _V8_ANY,
    "tinybrain-full-ah-b": _V8_RSP,
    "tinybrain-full-midq-s01": _V8_ANY,
    "tinybrain-full-midq-s02": _V8_ANY,
    "tinybrain-full-midq-s03": _V8_ANY,
    "tinybrain-full-midq-s04": _V8_ANY,
    "tinybrain-full-midq-s05": _V8_ANY,
    "tinybrain-full-midq-s06": _V8_ANY,
    "tinybrain-full-midq-s07": _V8_ANY,
    "tinybrain-full-midq-s08": _V8_ANY,
    "tinybrain-full-midq-s09": _V8_ANY,
    "tinybrain-full-midq-s10": _V8_ANY,
    "tinybrain-full-midq-s11": _V8_ANY,
    "tinybrain-full-midq-s12": _V8_ANY,
    "tinybrain-full-midq-s13": _V8_ANY,
    "tinybrain-full-midq-s14": _V8_ANY,
    "tinybrain-full-midq-s15": _V8_ANY,
    "tinybrain-full-midq-s16": _V8_ANY,
    "tinybrain-full-midq-s17": _V8_ANY,
    "tinybrain-full-midq-s18": _V8_ANY,
    "tinybrain-full-midq-s19": _V8_ANY,
    "tinybrain-full-midq-s20": _V8_ANY,
    "tinybrain-full-midq-s21": _V8_ANY,
    "tinybrain-full-midq-s22": _V8_ANY,
    "tinybrain-full-cpu-f": _V8_RSP,
    "tinybrain-full-midq-s23": _V8_ANY,
    "tinybrain-full-soon-a": _V8_RSP,
    "tinybrain-full-midq-s24": _V8_ANY,
    "tinybrain-full-soon-b": _V8_RSP,
    "tinybrain-full-p192-b": _V8_RSP,
    "tinybrain-full-p192-s01": _V8_ANY,
    "tinybrain-full-p192-s02": _V8_ANY,
    "tinybrain-full-p192-s03": _V8_ANY,
    "tinybrain-full-tight-e": _V8_RSP,
    "tinybrain-full-tq-s01": _V8_ANY,
    "tinybrain-full-tq-s02": _V8_ANY,
    "tinybrain-full-tight-ev": _V8_RSP,
    "tinybrain-full-tq-s03": _V8_ANY,
    "tinybrain-full-tq-s04": _V8_ANY,
    "tinybrain-full-tq-s05": _V8_ANY,
    "tinybrain-full-tq-s06": _V8_ANY,
    "tinybrain-full-quick-b1": _V8_RSP,
    "tinybrain-full-tq-s07": _V8_ANY,
    "tinybrain-full-tq-s08": _V8_ANY,
    "tinybrain-full-tq-s09": _V8_ANY,
    "tinybrain-full-tq-s10": _V8_ANY,
    "tinybrain-full-tq-s11": _V8_ANY,
    "tinybrain-full-tq-s12": _V8_ANY,
    "tinybrain-full-tq-s13": _V8_ANY,
    "tinybrain-full-tq-s14": _V8_ANY,
    "tinybrain-full-banks-a": _V8_RSP,
    "tinybrain-full-tq-s15": _V8_ANY,
    "tinybrain-full-tq-s16": _V8_ANY,
    "tinybrain-full-quick-ev2": _V8_ANY,
    "tinybrain-full-tq-s17": _V8_ANY,
    "tinybrain-full-tq-s18": _V8_ANY,
    "tinybrain-full-tq-s19": _V8_ANY,
    "tinybrain-full-join-a": _V8_RSP,
    "tinybrain-full-join-ev": _V8_RSP,
    "tinybrain-full-tq-s20": _V8_ANY,
    "tinybrain-full-tq-s21": _V8_ANY,
    "tinybrain-full-tq-s22": _V8_ANY,
    "tinybrain-full-table-a": _V8_RSP,
    "tinybrain-full-table-ev": _V8_RSP,
    "tinybrain-full-tq-s23": _V8_ANY,
    "tinybrain-full-tq-s24": _V8_ANY,
    "tinybrain-full-batch-a": _V8_RSP,
    "tinybrain-full-land4-a": _V8_RSP,
    "tinybrain-full-table-x": _V8_RSP,
    "tinybrain-full-table-s28": _V8_RSP,
    "tinybrain-full-final-a": _V8_RSP,
    "tinybrain-full-final-s01": _V8_ANY,
    "tinybrain-full-final-s02": _V8_ANY,
    "tinybrain-full-final-s03": _V8_ANY,
    "tinybrain-full-final-s04": _V8_ANY,
    "tinybrain-full-final-s05": _V8_ANY,
    "tinybrain-full-final-s06": _V8_ANY,
    "tinybrain-full-final-s07": _V8_ANY,
    "tinybrain-full-final-s08": _V8_ANY,
    "tinybrain-full-final-s09": _V8_ANY,
    "tinybrain-full-final-s10": _V8_ANY,
    "tinybrain-full-final-s11": _V8_ANY,
    "tinybrain-full-final-s12": _V8_ANY,
    "tinybrain-full-final-s13": _V8_ANY,
    "tinybrain-full-final-s14": _V8_ANY,
    "tinybrain-full-final-s15": _V8_ANY,
    "tinybrain-full-final-s16": _V8_ANY,
    "tinybrain-full-final-s17": _V8_ANY,
    "tinybrain-full-final-s18": _V8_ANY,
    "tinybrain-full-final-s19": _V8_ANY,
    "tinybrain-full-final-s20": _V8_ANY,
    "tinybrain-full-final-s21": _V8_ANY,
    "tinybrain-full-final-s22": _V8_ANY,
    "tinybrain-full-final-s23": _V8_ANY,
    "tinybrain-full-final-s24": _V8_ANY,
    "tinybrain-full-rankf-a": _V8_RSP,
    "tinybrain-full-rankf-s01": _V8_ANY,
    "tinybrain-full-headclock-b": _V8_RSP,
    "tinybrain-full-rankf-s02": _V8_ANY,
    "tinybrain-full-rankf-s03": _V8_ANY,
    "tinybrain-full-rankf-s04": _V8_ANY,
    "tinybrain-full-rankf-s05": _V8_ANY,
    "tinybrain-full-rankf-s06": _V8_ANY,
    "tinybrain-full-rankf-s07": _V8_ANY,
    "tinybrain-full-headclock-g": _V8_RSP,
    "tinybrain-full-rankf-s08": _V8_ANY,
    "tinybrain-full-rankf-s09": _V8_ANY,
    "tinybrain-full-rowfast-a": _V8_RSP,
    "tinybrain-full-rankf-s10": _V8_ANY,
    "tinybrain-full-rankf-s11": _V8_ANY,
    "tinybrain-full-rankf-s12": _V8_ANY,
    "tinybrain-full-rankf-s13": _V8_ANY,
    "tinybrain-full-rankf-s14": _V8_ANY,
    "tinybrain-full-rankf-s15": _V8_ANY,
    "tinybrain-full-rankf-s16": _V8_ANY,
    "tinybrain-full-packed-a": _V8_RSP,
    "tinybrain-full-rankf-s17": _V8_ANY,
    "tinybrain-full-rankf-s18": _V8_ANY,
    "tinybrain-full-packed-b": _V8_RSP,
    "tinybrain-full-rankf-s19": _V8_ANY,
    "tinybrain-full-rankf-s20": _V8_ANY,
    "tinybrain-full-packed-c": _V8_RSP,
    "tinybrain-full-rankf-s21": _V8_ANY,
    "tinybrain-full-rankf-s22": _V8_ANY,
    "tinybrain-full-fit-s0": _V8_RSP,
    "tinybrain-full-fit-s1": _V8_RSP,
    "tinybrain-full-rankf-s23": _V8_ANY,
    "tinybrain-full-fit-s2": _V8_RSP,
    "tinybrain-full-rankf-s24": _V8_ANY,
    "tinybrain-full-fit-s3": _V8_RSP,
    "tinybrain-full-fit-s4": _V8_RSP,
    "tinybrain-full-fit-s6": _V8_RSP,
    "tinybrain-full-fast-a": _V8_RSP,
    "tinybrain-full-fastv-s01": _V8_ANY,
    "tinybrain-full-fastv-s10": _V8_ANY,
    "tinybrain-full-erows-f": _V8_RSP,
    "tinybrain-full-fastv-s11": _V8_ANY,
    "tinybrain-full-fastv-s12": _V8_ANY,
    "tinybrain-full-fastw-s02": _V8_ANY,
    "tinybrain-full-fastw-s06": _V8_ANY,
    "tinybrain-full-fastv-s14": _V8_ANY,
    "tinybrain-full-fastw-s08": _V8_ANY,
    "tinybrain-full-fastv-s15": _V8_ANY,
    "tinybrain-full-fastv-s16": _V8_ANY,
    "tinybrain-full-promptq-a": _V8_RSP,
    "tinybrain-full-fastv-s18": _V8_ANY,
    "tinybrain-full-fastv-s19": _V8_ANY,
    "tinybrain-full-beside-a": _V8_RSP,
    "tinybrain-full-fastv-s21": _V8_ANY,
    "tinybrain-full-fastv-s22": _V8_ANY,
    "tinybrain-full-fastv-s24": _V8_ANY,
    "tinybrain-full-beside-b": _V8_RSP,
    "tinybrain-full-beside-c": _V8_RSP,
    "tinybrain-full-beside-d": _V8_RSP,
    "tinybrain-full-ahead-a": _V8_RSP,
    "tinybrain-full-ahead-b": _V8_RSP,
    "tinybrain-full-ahead-c": _V8_RSP,
    "tinybrain-full-ahead-d": _V8_RSP,
    "tinybrain-full-ahead-e": _V8_RSP,
    "tinybrain-full-flow-a": _V8_RSP,
    "tinybrain-full-general-a": _V8_RSP,
    "tinybrain-full-flow-b": _V8_RSP,
    "tinybrain-full-flowr-s01": _V8_ANY,
    "tinybrain-full-flowr-s02": _V8_ANY,
    "tinybrain-full-flowr-s03": _V8_ANY,
    "tinybrain-full-flowr-s04": _V8_ANY,
    "tinybrain-full-flowr-s05": _V8_ANY,
    "tinybrain-full-flowr-s06": _V8_ANY,
    "tinybrain-full-flowr-s07": _V8_ANY,
    "tinybrain-full-flowr-s08": _V8_ANY,
    "tinybrain-full-flowr-s09": _V8_ANY,
    "tinybrain-full-flowr-s10": _V8_ANY,
    "tinybrain-full-flowr-s11": _V8_ANY,
    "tinybrain-full-flowr-s12": _V8_ANY,
    "tinybrain-full-flowr-s15": _V8_ANY,
    "tinybrain-full-flowr-s13": _V8_ANY,
    "tinybrain-full-flowr-s14": _V8_ANY,
    "tinybrain-full-flowr-s16": _V8_ANY,
    "tinybrain-full-flowr-s17": _V8_ANY,
    "tinybrain-full-flowr-s18": _V8_ANY,
    "tinybrain-full-flowr-s19": _V8_ANY,
    "tinybrain-full-flowr-s20": _V8_ANY,
    "tinybrain-full-flowr-s21": _V8_ANY,
    "tinybrain-full-flowr-s23": _V8_ANY,
    "tinybrain-full-flowr-s24": _V8_ANY,
    "tinybrain-full-flow-c": _V8_RSP,
    "tinybrain-full-flow-e": _V8_RSP,
    "tinybrain-full-flow-f": _V8_RSP,
    "tinybrain-full-flow-g": _V8_RSP,
    "tinybrain-full-flow-h": _V8_RSP,
    "tinybrain-full-flow-o": _V8_RSP,
    "tinybrain-full-flow-p": _V8_RSP,
    "tinybrain-full-flow-q": _V8_RSP,
    "tinybrain-full-flow-r": _V8_RSP,
    "tinybrain-full-flow-u": _V8_RSP,
    "tinybrain-full-flow-v": _V8_RSP,
    "tinybrain-full-flow-s": _V8_RSP,
    "tinybrain-full-flow-w": _V8_RSP,
    "tinybrain-full-flow-x": _V8_RSP,
    "tinybrain-full-flow-y": _V8_RSP,
    "tinybrain-full-flow-z": _V8_RSP,
    "tinybrain-full-flowz-s05": _V8_ANY,
    "tinybrain-full-flowz-s01": _V8_ANY,
    "tinybrain-full-flowz-s03": _V8_ANY,
    "tinybrain-full-flowz-s04": _V8_ANY,
    "tinybrain-full-flowz-s02": _V8_ANY,
    "tinybrain-full-flowz-s06": _V8_ANY,
    "tinybrain-full-flowz-s07": _V8_ANY,
    "tinybrain-full-flowz-s08": _V8_ANY,
    "tinybrain-full-flowz-s09": _V8_ANY,
    "tinybrain-full-flow-aj": _V8_RSP,
    "tinybrain-full-flowz-s10": _V8_ANY,
    "tinybrain-full-flowz-s11": _V8_ANY,
    "tinybrain-full-flowz-s12": _V8_ANY,
    "tinybrain-full-flowz-s13": _V8_ANY,
    "tinybrain-full-flowz-s14": _V8_ANY,
    "tinybrain-full-flowaj-s03": _V8_ANY,
    "tinybrain-full-flowaj-s01": _V8_ANY,
    "tinybrain-full-flowaj-s04": _V8_ANY,
    "tinybrain-full-flowaj-s02": _V8_ANY,
    "tinybrain-full-flowaj-s05": _V8_ANY,
    "tinybrain-full-flowaj-s06": _V8_ANY,
    "tinybrain-full-flowaj-s07": _V8_ANY,
    "tinybrain-full-flowaj-s08": _V8_ANY,
    "tinybrain-full-flowaj-s09": _V8_ANY,
    "tinybrain-full-flowaj-s10": _V8_ANY,
    "tinybrain-full-flowaj-s11": _V8_ANY,
    "tinybrain-full-flowaj-s12": _V8_ANY,
    "tinybrain-full-flowaj-s13": _V8_ANY,
    "tinybrain-full-flowaj-s14": _V8_ANY,
    "tinybrain-full-flow-ak": _V8_RSP,
    "tinybrain-full-flowaj-s15": _V8_ANY,
    "tinybrain-full-flowaj-s16": _V8_ANY,
    "tinybrain-full-flowaj-s17": _V8_ANY,
    "tinybrain-full-flowaj-s18": _V8_ANY,
    "tinybrain-full-flowaj-s19": _V8_ANY,
    "tinybrain-full-flowaj-s20": _V8_ANY,
    "tinybrain-full-flowaj-s21": _V8_ANY,
    "tinybrain-full-flowaj-s22": _V8_ANY,
    "tinybrain-full-flowaj-s23": _V8_ANY,
    "tinybrain-full-flowaj-s24": _V8_ANY,
    "tinybrain-full-flowak-s07": _V8_ANY,
    "tinybrain-full-flowak-s21": _V8_ANY,
    "tinybrain-full-flow-al": _V8_RSP,
    "tinybrain-full-flow-am": _V8_RSP,
    "tinybrain-full-flow-an": _V8_RSP,
    "tinybrain-full-flow-ao": _V8_RSP,
    "tinybrain-full-flow-t": _V8_RSP,
    "tinybrain-full-flowan-s21": _V8_ANY,
    "tinybrain-full-flowz-s15": _V8_ANY,
    "tinybrain-full-flowz-s16": _V8_ANY,
    "tinybrain-full-flowz-s17": _V8_ANY,
    "tinybrain-full-flowz-s18": _V8_ANY,
    "tinybrain-full-flowz-s19": _V8_ANY,
    "tinybrain-full-flowz-s20": _V8_ANY,
    "tinybrain-full-flowz-s21": _V8_ANY,
    "tinybrain-full-flowz-s22": _V8_ANY,
    "tinybrain-full-flowz-s23": _V8_ANY,
    "tinybrain-full-flowz-s24": _V8_ANY,
    "tinybrain-full-flow-ap": _V8_RSP,
    "tinybrain-full-flow-aq": _V8_RSP,
    "tinybrain-full-ax-c1": _V8_RSP,
    "tinybrain-full-flowan-s01": _V8_ANY,
    "tinybrain-full-flowan-s02": _V8_ANY,
    "tinybrain-full-flowan-s03": _V8_ANY,
    "tinybrain-full-flowan-s04": _V8_ANY,
    "tinybrain-full-flowan-s05": _V8_ANY,
    "tinybrain-full-flowan-s06": _V8_ANY,
    "tinybrain-full-flowan-s07": _V8_ANY,
    "tinybrain-full-flowan-s08": _V8_ANY,
    "tinybrain-full-flowan-s09": _V8_ANY,
    "tinybrain-full-flowan-s10": _V8_ANY,
    "tinybrain-full-flowan-s11": _V8_ANY,
    "tinybrain-full-flowan-s12": _V8_ANY,
    "tinybrain-full-ax-u2": _V8_ANY,
    "tinybrain-full-flowan-s13": _V8_ANY,
    "tinybrain-full-flowan-s14": _V8_ANY,
    "tinybrain-full-flowan-s15": _V8_ANY,
    "tinybrain-full-b2-a14": _V8_ANY,
    "tinybrain-full-b2-a22": _V8_RSP,
    "tinybrain-full-b2-a35": _V8_ANY,
    "tinybrain-full-b2-b14": _V8_ANY,
    "tinybrain-full-b2-b35": _V8_ANY,
    "tinybrain-full-flowan-s16": _V8_ANY,
    "tinybrain-full-flowan-s17": _V8_ANY,
    "tinybrain-full-flowan-s19": _V8_ANY,
    "tinybrain-full-flowan-s18": _V8_ANY,
    "tinybrain-full-flowan-s20": _V8_ANY,
    "tinybrain-full-flowao-s21": _V8_ANY,
    "tinybrain-full-ax-p3": _V8_RSP,
    "tinybrain-full-ax-p4": _V8_RSP,
    "tinybrain-full-flowan-s23": _V8_ANY,
    "tinybrain-full-flowan-s24": _V8_ANY,
    "tinybrain-full-flowao-s03": _V8_ANY,
    "tinybrain-full-flowan-s22": _V8_ANY,
    "tinybrain-full-flowao-s01": _V8_ANY,
    "tinybrain-full-ax-f1": _V8_RSP,
    "tinybrain-full-flowao-s02": _V8_ANY,
    "tinybrain-full-ax-l1": _V8_ANY,
    "tinybrain-full-ax-y22": _V8_RSP,
    "tinybrain-full-ax-y14": _V8_ANY,
    "tinybrain-full-flowan-b08": _V8_ANY,
    "tinybrain-full-ax-y35": _V8_ANY,
    "tinybrain-full-flowan-b12": _V8_ANY,
    "tinybrain-full-flowan-b16": _V8_ANY,
    "tinybrain-full-flowan-b04": _V8_ANY,
    "tinybrain-full-flowan-b20": _V8_ANY,
    "tinybrain-full-flowan-b28": _V8_ANY,
    "tinybrain-full-flowan-b36": _V8_ANY,
    "tinybrain-full-ax-p5": _V8_ANY,
    "tinybrain-full-ax-v1-s02": _V8_ANY,
    "tinybrain-full-ax-pv-s05": _V8_ANY,
    "tinybrain-full-ax-v1-s05": _V8_ANY,
    "tinybrain-full-flowan-b44": _V8_ANY,
    "tinybrain-full-flowan-b52": _V8_ANY,
    "tinybrain-full-flowan-b56": _V8_ANY,
    "tinybrain-full-flowan-b01": _V8_ANY,
    "tinybrain-full-ax-f2": _V8_RSP,
    "tinybrain-full-ax-q5": _V8_RSP,
    "tinybrain-full-ax-m5": _V8_RSP,
    "tinybrain-full-ax-m4": _V8_RSP,
    "tinybrain-full-ax-sl5": _V8_RSP,
    "tinybrain-full-ax-m5-b04": _V8_ANY,
    "tinybrain-full-ax-m5-b08": _V8_ANY,
    "tinybrain-full-ax-m5-b12": _V8_ANY,
    "tinybrain-full-ax-m5-b16": _V8_ANY,
    "tinybrain-full-ax-m5-b20": _V8_ANY,
    "tinybrain-full-ax-m5-b28": _V8_ANY,
    "tinybrain-full-ax-m5-b36": _V8_ANY,
    "tinybrain-full-ax-rpt4": _V8_RSP,
    "tinybrain-full-ax-n1": _V8_RSP,
    "tinybrain-full-ax-m5-b44": _V8_ANY,
    "tinybrain-full-ax-m5-b52": _V8_ANY,
    "tinybrain-full-ax-m5-b56": _V8_ANY,
    "tinybrain-full-ax-m5-b01": _V8_ANY,
    "tinybrain-full-ax-n2": _V8_RSP,
    "tinybrain-full-ax-n3": _V8_RSP,
    "tinybrain-full-ax-n4": _V8_RSP,
    "tinybrain-full-ax-nu4": _V8_RSP,
    "tinybrain-full-ax-n5": _V8_RSP,
    "tinybrain-full-ax-nu5": _V8_RSP,
    "tinybrain-full-ax-n6": _V8_RSP,
    "tinybrain-full-ax-nu6": _V8_RSP,
    "tinybrain-full-ax-npad1408": _V8_RSP,
    "tinybrain-full-ax-nupad1408": _V8_RSP,
    "tinybrain-full-ax-lat18": _V8_RSP,
    "tinybrain-full-ax-bound18": _V8_RSP,
    "tinybrain-full-ax-fast-b08": _V8_ANY,
    "tinybrain-full-ax-fast-b16": _V8_ANY,
    "tinybrain-full-ax-fast-b12": _V8_ANY,
    "tinybrain-full-ax-fast-b04": _V8_ANY,
    "tinybrain-full-ax-first960": _V8_RSP,
    "tinybrain-full-ax-fast-b28": _V8_ANY,
    "tinybrain-full-ax-fast-b20": _V8_ANY,
    "tinybrain-full-ax-fast-b36": _V8_ANY,
    "tinybrain-full-ax-fast-b44": _V8_ANY,
    "tinybrain-full-ax-post448": _V8_RSP,
    "tinybrain-full-ax-fast-b52": _V8_ANY,
    "tinybrain-full-ax-fast-b56": _V8_ANY,
    "tinybrain-full-ax-fast-b01": _V8_ANY,
    "tinybrain-full-ax-gpx1184": _V8_RSP,
    "tinybrain-full-ax-line-b08": _V8_ANY,
    "tinybrain-full-ax-line-b16": _V8_ANY,
    "tinybrain-full-ax-line-b12": _V8_ANY,
    "tinybrain-full-ax-line-b04": _V8_ANY,
    "tinybrain-full-ax-line-b28": _V8_ANY,
    "tinybrain-full-ax-line-b20": _V8_ANY,
    "tinybrain-full-ax-line-b36": _V8_ANY,
    "tinybrain-full-ax-line-b44": _V8_ANY,
    "tinybrain-full-ax-line-b52": _V8_ANY,
    "tinybrain-full-ax-line-b01": _V8_ANY,
    "tinybrain-full-ax-line-b56": _V8_ANY,
    "tinybrain-full-ax-gf133r6-cold": _V8_RSP,
    "tinybrain-full-ax-gf133r6-filled": _V8_RSP,
    "tinybrain-full-ax-gf133r8-cold": _V8_RSP,
    "tinybrain-full-ax-gf133r8-filled": _V8_RSP,
    "tinybrain-full-ax-edge4": _V8_RSP,
    "tinybrain-full-ax-edge4-empty": _V8_RSP,
    "tinybrain-full-ax-edge5": _V8_RSP,
    "tinybrain-full-ax-edge5-empty": _V8_RSP,
    "tinybrain-full-ax-qhome2": _V8_RSP,
    "tinybrain-full-ax-q4exp1": _V8_RSP,
    "tinybrain-full-ax-attg2": _V8_RSP,
    "tinybrain-full-ax-order-joint5-cold": _V8_RSP,
    "tinybrain-full-ax-order-joint5-filled": _V8_RSP,
    "tinybrain-full-ax-rstage1": _V8_RSP,
    "tinybrain-full-ax-qpready1": _V8_RSP,
    "tinybrain-full-ax-rstage-fine1": _V8_RSP,
    "tinybrain-full-ax-q4exp-pad1": _V8_RSP,
    "tinybrain-full-ax-edge6": _V8_RSP,
    "tinybrain-full-ax-edge6-empty": _V8_RSP,
    "tinybrain-full-ax-gf-first12-cold": _V8_RSP,
    "tinybrain-full-ax-gf-first12-filled": _V8_RSP,
    "tinybrain-full-ax-comboa-joint2-filled": _V8_RSP,
    "tinybrain-full-ax-comboa-joint2-cold": _V8_RSP,
    "tinybrain-full-ax-comboa-map1-filled": _V8_RSP,
    "tinybrain-full-ax-a133first-ord1-cold": _V8_RSP,
    "tinybrain-full-ax-a133first-ord1-filled": _V8_RSP,
    "tinybrain-full-ax-a133full-ord1-cold": _V8_RSP,
    "tinybrain-full-ax-a133full-ord1-filled": _V8_RSP,
    "tinybrain-full-ax-afix-ord2-filled": _V8_RSP,
    "tinybrain-full-ax-afix-ord2-cold": _V8_RSP,
    "tinybrain-full-ax-afix-match1-filled": _V8_RSP,
    "tinybrain-full-ax-afix-match1-cold": _V8_RSP,
    "tinybrain-full-ax-a183ctl-100-filled": _V8_RSP,
    "tinybrain-full-ax-a183ctl-100-cold": _V8_RSP,
    "tinybrain-full-ax-a183ctl-133-filled": _V8_RSP,
    "tinybrain-full-ax-a183ctl-133-cold": _V8_RSP,
    "tinybrain-full-ax-a133trim-match1-filled": _V8_RSP,
    "tinybrain-full-ax-a133trim-match1-cold": _V8_RSP,
    "tinybrain-full-ax-ajoin-match2-filled": _V8_RSP,
    "tinybrain-full-ax-b133-joint1-filled": _V8_RSP,
    "tinybrain-full-ax-b133-joint1-cold": _V8_RSP,
    "tinybrain-full-ax-q133lean-map3-cold": _V8_RSP,
    "tinybrain-full-ax-q133lean-map3-filled": _V8_RSP,
    "tinybrain-full-ax-q133lean-p2-cold": _V8_RSP,
    "tinybrain-full-ax-q133lean-p2-filled": _V8_RSP,
    "tinybrain-full-ax-q133min-a1-cold": _V8_RSP,
    "tinybrain-full-ax-q133min-a1-filled": _V8_RSP,
    "tinybrain-full-ax-q133early-a1-cold": _V8_RSP,
    "tinybrain-full-ax-q133early-a1-filled": _V8_RSP,
    "tinybrain-full-ax-q133prompt-control": _V8_RSP,
    "tinybrain-full-ax-q133prompt-runtime2": _V8_ANY,
    "tinybrain-full-ax-q133early-q6claim2-cold": _V8_RSP,
    "tinybrain-full-ax-q133early-q6claim2-filled": _V8_RSP,
    "tinybrain-full-ax-q133early-q6claim3-cold": _V8_RSP,
    "tinybrain-full-ax-q133early-q6claim3-filled": _V8_RSP,
    "tinybrain-full-ax-q133early-q6claim3speed-cold": _V8_RSP,
    "tinybrain-full-ax-q133early-q6claim3speed-filled": _V8_RSP,
    "tinybrain-full-ax-q133early-q6claim3trace3-filled": _V8_RSP,
    "tinybrain-full-ax-q133idlehead4-cold": _V8_RSP,
    "tinybrain-full-ax-q133idlehead4-filled": _V8_RSP,
    "tinybrain-full-ax-q133q6peak2-cold": _V8_RSP,
    "tinybrain-full-ax-q133q6peak2-filled": _V8_RSP,
    "tinybrain-full-ax-runtime2-length11-cold": _V8_ANY,
    "tinybrain-full-ax-runtime2-length27-cold": _V8_ANY,
    "tinybrain-full-ax-runtime2-length36-cold": _V8_ANY,
    "tinybrain-full-ax-q133q6peak3-filled": _V8_RSP,
    "tinybrain-full-ax-q133q6peak3-cold": _V8_RSP,
    "tinybrain-full-ax-q133head6b-cold": _V8_RSP,
    "tinybrain-full-ax-q133head6b-filled": _V8_RSP,
    "tinybrain-full-ax-q133head6-runtime2-length11-cold": _V8_ANY,
    "tinybrain-full-ax-runtime2-length8-cold": _V8_ANY,
    "tinybrain-full-ax-q133reuse-runtime3-ax11": _V8_ANY,
    "tinybrain-full-ax-q133reuse-runtime3-ax22": _V8_ANY,
    "tinybrain-full-ax-q133-runtime3-control-ax11": _V8_ANY,
    "tinybrain-full-ax-q133-runtime3-control-ax22": _V8_ANY,
    "tinybrain-full-pause-peak3-filled22": _V8_RSP,
    "tinybrain-full-ax-q133peak3-routers-cold": _V8_RSP,
    "tinybrain-full-ax-q133peak3-routers-filled": _V8_RSP,
    "tinybrain-full-ax-q133peak3-relaxed-cold": _V8_RSP,
    "tinybrain-full-ax-q133peak3-relaxed-filled": _V8_RSP,
    "tinybrain-full-ax-q133peak3-card-a-loops-cold": _V8_RSP,
    "tinybrain-full-ax-q133peak3-card-a-loops-filled": _V8_RSP,
    "tinybrain-full-ax-q133peak3-card-ab10-cold": _V8_RSP,
    "tinybrain-full-ax-q133peak3-card-ab10-filled": _V8_RSP,
    "tinybrain-full-ax-q133-runtime3-compact1-ax22-cold": _V8_ANY,
    "tinybrain-full-ax-q133-runtime3-compact1-ax22-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined3-ax22-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined3-ax22-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-ax22-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-ax22-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-ax11-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s21": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s02": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s16": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s14": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s18": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s23": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s23-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s21-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s01-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s03-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s04-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s05-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s06-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s07-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-order-poor1": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-order-best4": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s08-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s09-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s10-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s11-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s12-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s13-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s15-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s17-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s19-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s20-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s22-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-s24-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-filled": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s02-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s14-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s16-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s18-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s21-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s23-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-tail4-cold": _V8_ANY,
    "tinybrain-full-ax-q133-joined4d-refill-attn4-tail4-filled": _V8_ANY,
    # Full check: gateware/sd100/receipt.py on the retained usb.log.
    "tinybrain-sd100-pi2": ("TBZP", "TBZP,END,rate=2,mask=255,drain=1,release=1", None),
    "tinybrain-sd100-pi": ("TBZP", "TBZP,END,rate=2,mask=255,drain=1,release=1", None),
    "tinybrain-haidass-check": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-haidass-a": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-haidass-b": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-haidass-c": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-haidass-d": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-haidass-e": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-haidass-f": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-haidass-g": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd-small": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd4": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd4q": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd4e": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd4p": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd5a": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd5b": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd6a": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-hd6b": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-t64kl-bsc": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-t64kl-layc": ("TBHD", "TBHD,END,finish=0,failure=0,ids=27179,1938,26,10238,28,1498,314,63,499,92,30,11231", None),
    "tinybrain-sd-jumps5": ("TBZP", "TBZP,END,jumps=112,drain=1,release=1", None),
    "tinybrain-sd-joins": ("TBZJ", "TBZJ,END,joins=29,samples=60,diff=0,drain=1,release=1", None),
    "tinybrain-register-timing": ("REGT", "REGT,END,ok=1,errors=0,expected=53437632,error=0", None),
    "tinybrain-sd-jumps4": ("TBZP", "TBZP,END,jumps=112,drain=1,release=1", None),
    "tinybrain-sd-jumps3": ("TBZP", "TBZP,END,jumps=112,drain=1,release=1", None),
    "tinybrain-sd-jumps2": ("TBZP", "TBZP,END,jumps=112,drain=1,release=1", None),
    "tinybrain-sd-jumps": ("TBZP", "TBZP,END,jumps=112,drain=1,release=1", None),
    "tinybrain-sd100": ("TBZP", "TBZP,END,rate=2,mask=255,drain=1,release=1", None),
}


GENERIC_PREFIX = None


def verify_generic(data, prefix):
    text = unpad(data).decode("utf-8", errors="replace")
    if not text.endswith("\n"):
        raise ValueError("incomplete final line")
    rows = [line.lstrip("\0") for line in text.splitlines()]
    ends = [line for line in rows if line.startswith(prefix)]
    if len(ends) != 1:
        raise ValueError("missing or duplicate generic terminal")
    return {"terminal": ends[0], "mode": "plain"}


def verify_plain(fixture, lines):
    tag, end, ids = PLAIN_GUESTS[fixture]
    rows = [line.lstrip("\0") for line in lines]
    ends = [row for row in rows if row in terminals(fixture)]
    if len(ends) != 1 or any(row.startswith(tag + ",FAIL,") for row in rows):
        raise ValueError("missing or unsuccessful plain guest END")
    found = [row for row in rows if row.startswith(tag + ",IDS,")]
    if ids and (len(found) != 1 or not found[0].startswith(ids)):
        raise ValueError(f"unexpected token IDs: {found}")
    return {"terminal": ends[0], "ids": found[0] if found else None, "mode": "plain"}


def terminals(fixture):
    if fixture == "generic-plain" and GENERIC_PREFIX:
        return ()
    if fixture in PLAIN_GUESTS:
        tag, end, _ = PLAIN_GUESTS[fixture]
        return (end,) if end else tuple(
            f"{tag},END,prompt={p},steps={n},stop={stop},bad=0,drain=1,release=1"
            for p in range(1, 129) for n in range(1, 130 - p) for stop in (0, 1))
    if fixture in STAGED_SERIES_TAGS:
        tag = STAGED_SERIES_TAGS[fixture]
        long_prompt = (fixture in (JOINT_WHOLE_V6_VO_B10_FIXTURE, JOINT_WHOLE_V6_VO_B10_OFF_FIXTURE,
                                   "tinybrain-router-choice-b10-cpu", "tinybrain-router-choice-b10-selected",
                                   "tinybrain-router-choice-b10-auto",
                                   "tinybrain-router-b10-copy", "tinybrain-router-b10-view",
                                   "tinybrain-router-b10-conflict", "tinybrain-router-b10-clear",
                                   "tinybrain-router-b10-prior32", "tinybrain-router-b10-prior33",
                                   *JOINT_WHOLE_V6_RETENTION_B10_FIXTURES) or
                       fixture in (RESIDENT_B10_TAGS | JOINT_B10_TAGS))
        prompt, cap = (25, 11) if long_prompt else (23, 3)
        if fixture in JOINT_WHOLE_V6_PROMPT33_FIXTURES:
            prompt = 33
        if fixture in ("tinybrain-joint-whole-v6-q6d-b42", "tinybrain-joint-whole-v6-q6d-b42-probe",
                       "tinybrain-joint-whole-v6-q6d-b42-head", "tinybrain-joint-whole-v6-q6d-b42-clock"):
            prompt, cap = 24, 2
        if fixture in ("tinybrain-joint-whole-v6-q6d-b50",
                       "tinybrain-joint-whole-v6-q6d-b50-serial-head",
                       "tinybrain-joint-whole-v6-q6d-b50-dense-view",
                       "tinybrain-joint-whole-v6-q6d-b50-dense-keep"):
            prompt, cap = 22, 11
        end = f"{tag},END,prompt={prompt}"
        suffix = "bad=0,drain=1,release=1"
        return (
            *(f"{end},steps={steps},stop=1,{suffix}" for steps in range(cap + 1)),
            f"{end},steps={cap},stop=0,{suffix}",
        )
    if fixture == "tinybrain-expert-roll":
        return ("TBW4,END,runs=2,words=10240,bad=0,drain=1,release=1",)
    if fixture == "tinybrain-staging":
        return tinybrain_staging_log.TERMINALS
    if fixture == "tinybrain-stage-fast":
        return tinybrain_staging_log.FAST_TERMINALS
    if fixture in ("tinybrain-inventory", "tinybrain-paths"):
        return tinybrain_inventory_log.TERMINALS
    if fixture == "tinybrain-fast-close":
        return ()
    if fixture in ANSWER_ENDS:
        return ()  # No constant END. Length, generation and Count are observations.
    if fixture == "haidass-prefix-panel":
        return (haidass_acc_active_log.PANEL_END, haidass_acc_active_log.PANEL_FALLBACK)
    if fixture == "haidass-qkv-reuse":
        return (haidass_qkv_reuse_log.END, haidass_qkv_reuse_log.FALLBACK)
    if fixture == "haidass-row-pair":
        return (haidass_row_pair_log.END, haidass_row_pair_log.FALLBACK)
    if fixture == "haidass-pair-active":
        return (haidass_row_pair_log.ACTIVE_END, haidass_row_pair_log.ACTIVE_FALLBACK)
    if fixture == "haidass-gate-sweep":
        return (haidass_gate_sweep_log.END, haidass_gate_sweep_log.FALLBACK)
    if fixture == "haidass-consecutive-gate":
        return (haidass_consecutive_gate_log.END, haidass_consecutive_gate_log.FALLBACK)
    if fixture == "haidass-pi-reissue":
        return (haidass_pi_reissue_log.END, haidass_pi_reissue_log.FALLBACK)
    if fixture == "haidass-vocab-window":
        return (haidass_vocab_window_log.END, haidass_vocab_window_log.FALLBACK)
    if fixture == "haidass-vocab-pipeline":
        return (haidass_vocab_pipeline_log.END, haidass_vocab_pipeline_log.FALLBACK)
    if fixture == "haidass-vocab-sum":
        return (haidass_vocab_sum_log.END, haidass_vocab_sum_log.FALLBACK)
    if fixture == "haidass-h6-window":
        return haidass_h6_window_log.TERMINALS
    if fixture == "haidass-prefix-row":
        return (haidass_acc_active_log.ROW_END, haidass_acc_active_log.ROW_FALLBACK)
    if fixture == "haidass-acc-active":
        return (haidass_acc_active_log.END, haidass_acc_active_log.FALLBACK)
    if fixture == "haidass-acc":
        return (haidass_acc_log.END, haidass_acc_log.FALLBACK)
    if fixture == "v6-value-a12":
        return (v6_value_rsp_log.A12_END, v6_value_rsp_log.A12_FALLBACK)
    if fixture == "v6-value-rsp":
        return (v6_value_rsp_log.END, v6_value_rsp_log.FALLBACK)
    if fixture == "v6-value-q8":
        return (v6_value_q8_log.END, v6_value_q8_log.FALLBACK)
    if fixture == "v6-value-multi":
        return (v6_value_q8_log.MULTI_END, v6_value_q8_log.MULTI_FALLBACK)
    if fixture == "v6-value-decode":
        return (v6_value_q8_log.DECODE_END, v6_value_q8_log.DECODE_FALLBACK)
    if fixture == "v6-value-ordered":
        return (v6_value_q8_log.ORDERED_END, v6_value_q8_log.ORDERED_FALLBACK)
    if fixture == "v6-value-block":
        return (v6_value_q8_log.BLOCK_END, v6_value_q8_log.BLOCK_FALLBACK)
    if fixture == "v6-value-exact32":
        return (v6_value_q8_log.EXACT32_END, v6_value_q8_log.EXACT32_FALLBACK)
    if fixture == "v6-value-prompt":
        return (v6_value_q8_log.PROMPT_END, v6_value_q8_log.PROMPT_FALLBACK)
    if fixture == "v6-value-exact-pair":
        return (v6_value_q8_log.PAIR_END, v6_value_q8_log.PAIR_FALLBACK)
    if fixture == "v6-value-pipeline":
        return (v6_value_pipeline_log.END, v6_value_pipeline_log.FALLBACK)
    if fixture == "v6-body-scale":
        return (v6_body_scale_log.END, v6_body_scale_log.FALLBACK)
    if fixture == "v6-head-pipeline":
        return (v6_head_pipeline_log.END, v6_head_pipeline_log.FALLBACK)
    if fixture == "v6-head-signed-stream":
        return (v6_head_signed_stream_log.END, v6_head_signed_stream_log.FALLBACK)
    if fixture == "v6-head-sd":
        return (v6_head_sd_log.END, v6_head_sd_log.FALLBACK)
    if fixture == "v6-signed-pi":
        return (v6_signed_pi_log.END, v6_signed_pi_log.FALLBACK)
    if fixture == "v6-bank-pi":
        return (v6_bank_pi_log.END, v6_bank_pi_log.FALLBACK)
    if fixture == "v6-activation-carry":
        return (v6_activation_carry_log.END, v6_activation_carry_log.FALLBACK)
    if fixture == "v6-split-checkpoint":
        return (v6_split_checkpoint_log.END, v6_split_checkpoint_log.FALLBACK)
    if fixture == "v6-gate48":
        return (v6_gate48_log.END, v6_gate48_log.FALLBACK)
    if fixture == "v6-k3-stripe":
        return (v6_k3_stripe_log.END, v6_k3_stripe_log.FALLBACK)
    if fixture == "v6-k3-color":
        return (v6_k3_stripe_log.COLOR_END, v6_k3_stripe_log.COLOR_FALLBACK)
    if fixture == "v6-qkv-train":
        return (v6_qkv_train_log.END, v6_qkv_train_log.FALLBACK)
    if fixture == "v6-qkv-train-scheduled":
        return (v6_qkv_train_log.SCHEDULED_END, v6_qkv_train_log.SCHEDULED_FALLBACK)
    if fixture == "v6-qkv-owned":
        return (v6_qkv_owned_log.END, v6_qkv_owned_log.FALLBACK)
    if fixture == "v6-qkv-layer":
        return (v6_qkv_layer_log.END, v6_qkv_layer_log.FALLBACK)
    if fixture == "v6-qkv-wide":
        return (v6_qkv_layer_log.WIDE_END, v6_qkv_layer_log.WIDE_FALLBACK)
    if fixture == "v6-qkv-reduce":
        return (v6_qkv_layer_log.REDUCE_END, v6_qkv_layer_log.REDUCE_FALLBACK)
    if fixture == "v6-qkv-context":
        return (v6_qkv_context_log.END, v6_qkv_context_log.FALLBACK)
    if fixture == "v6-qkv-distribution":
        return (v6_qkv_context_log.DISTRIBUTION_END, v6_qkv_context_log.DISTRIBUTION_FALLBACK)
    if fixture == "v6-qkv-concurrent":
        return (v6_qkv_layer_log.CONCURRENT_END, v6_qkv_layer_log.CONCURRENT_FALLBACK)
    if fixture == "v6-logical-order":
        return (v6_logical_order_log.END, v6_logical_order_log.FALLBACK)
    if fixture == "v6-rank-transition":
        return (v6_logical_order_log.RT_END, v6_logical_order_log.RT_FALLBACK)
    if fixture == "v6-hint-landing":
        return (v6_early_router_log.LANDING_END, v6_early_router_log.LANDING_FALLBACK)
    if fixture == "v6-head-dual":
        return (v6_head_stream_log.DUAL_END, v6_head_stream_log.DUAL_FALLBACK)
    if fixture == "v6-head-scales":
        return (v6_head_stream_log.SCALES_END, v6_head_stream_log.SCALES_FALLBACK)
    if fixture in ("v6-head-stream", "v6-head-bounded"):
        return (v6_head_stream_log.END, v6_head_stream_log.FALLBACK)
    if fixture == "v6-consumer-count":
        return (v6_consumer_pi_log.COUNT_END, v6_consumer_pi_log.COUNT_FALLBACK)
    if fixture == "v6-consumer-pi":
        return (v6_consumer_pi_log.END, v6_consumer_pi_log.FALLBACK)
    if fixture == "pi-issue":
        return (sc64_issue_log.END, sc64_issue_log.FALLBACK)
    if fixture == "pi-crossing":
        return sc64_crossing_log.TERMINALS
    if fixture in ("pi", "phase", "mixed", "anchor", "dither", "holdout"):
        return (TERMINALS[fixture], q8_pi_log.FALLBACK)
    if fixture in ("sd", "cadence", "consumer", "volume", "join", "engine", "stream", "extent",
                   "pace", "window", "sd-rsp", "sd-look", "sd-watch", "sd-live", "sd-scan",
                   "sd-retire", "sd-resident", "sd-cache", "sd-duo", "sd-slice", "sd-gated",
                   "sd-gated-watch", "sd-place", "sd-cross", "sd-factor", "sd-order", "sd-gated-look",
                   "sd-gated-look-watch", "sd-tail-release", "sd-bridge", "sd-mid", "sd-chain", "sd-chain-watch",
                   "sd-chain-slots", "sd-chain-length", "sd-chain-tile", "sd-chain-tile-watch",
                   "sd-chain-probe", "sd-chain-hot", "sd-chain-partition", "sd-chain-phase", "sd-chain-distinct",
                   "sd-chain-balance",
                   "sd-chain-resident", "sd-chain-prefix", "sd-handoff", "sd-rank", "sd-rank-watch", "sd-depth", "sd-long",
                   "sd-choice", "sd-range", "sd-table", "sd-chain-all-hot", "sd-chain-resident-watch",
                   "sd-restart", "sd-phase", "sd-phase-cross", "sd-phase-split", "sd-phase-holdout"):
        return (TERMINALS[fixture], q8_sd_log.FALLBACK)
    return (TERMINALS[fixture],)


def selection(lines):
    """One eight-check selector capture with both ABBA BAAB sequences."""
    records = iter(lines)
    results = {}
    for fixture, first, second, bits, gate in CHECKS:
        key = f"Q8_SELECT,CHECK,fixture={fixture},first={first},second={second}"
        if next(records, None) != f"{key},gap_bits={bits},rescore={gate},errors=0":
            raise ValueError(f"incorrect or missing selector check {fixture}")
        if fixture not in ("scrambled", "ascending"):
            continue
        counts = {"top_one": [], "top_two": []}
        for index, code in enumerate("12212112"):
            arm = "top_one" if code == "1" else "top_two"
            tag = f"Q8_SELECT,COUNT,fixture={fixture},arm={arm},pass={index},total="
            row = next(records, "")
            if not row.startswith(tag) or not re.fullmatch("[0-9]+", row[len(tag):]):
                raise ValueError(f"incorrect selector pass {fixture}/{index}")
            value = int(row[len(tag):])
            if not 0 < value < 2**32:
                raise ValueError("invalid selector Count")
            counts[arm].append(value)
        counts["delta_mean_count"] = mean(counts["top_two"]) - mean(counts["top_one"])
        results[fixture] = counts
    if next(records, None) != TERMINALS["select"] or next(records, None) is not None:
        raise ValueError("expected a single selector terminal")
    return results


def unpad(data):
    """Allow NUL padding between complete debug lines, preserving raw capture."""
    return re.sub(rb"(?<=\n)\x00+", b"", data)


def _validator(module_name, source, entry="validate"):
    try:
        validator = getattr(import_module(module_name), entry)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        path = Path(__file__).resolve().parents[1] / "benchmarks/n64" / source
        validator = run_path(str(path))[entry]
    return validator


def verify(fixture, data, *, diagnose_splits=False, rejected_inventory=False, physical=True,
           rom_zhash=None):
    """Check an entire text trace. A terminal alone is insufficient."""
    if diagnose_splits and fixture not in ("reduce", "padded", "break"):
        raise ValueError("split diagnosis requires the reducer fixture")
    if rejected_inventory and fixture not in ("tinybrain-inventory", "tinybrain-paths"):
        raise ValueError("expected a rejected inventory")
    if fixture == "generic-plain" and GENERIC_PREFIX:
        return verify_generic(data, GENERIC_PREFIX)
    text = unpad(data).decode("utf-8", errors="replace")
    if any(marker in text for marker in FAULTS):
        raise ValueError("guest fault in log")
    if not text.endswith("\n"):
        raise ValueError("incomplete final line")
    lines = text.splitlines()
    if fixture in PLAIN_GUESTS:
        return verify_plain(fixture, lines)
    relevant_prefixes = (
        PREFIXES + ("TBZP,", "TBZC,", "TBZS,", "TBZE,", "TBZF,", "TBZN,", "TBZB,", "TBZG,", "TBGP,", "TBGO,", "TBGI,", "TBGF,", "TBGL,", "TBGC,", "TBLB,", "TBLR,", "TBLD,", "TBLW,", "TBLP,",
                    "TBW4,", "TBLQ,", "TBLU,", "TBLV,", "TBNV,", "TBND,", "TBMG,", "TBMD,", "TBMT,", "TBMH,", "TBMA,", "TBJR,", "STATUS,heldout_x5_v6,", "SAVE_DMA_COMPLETE,")
        + tuple(tag + "," for tag in STAGED_SERIES_TAGS.values()) + ("TBQI,",)
    )
    relevant = [line for line in lines if line.startswith(relevant_prefixes)]
    if fixture == "tinybrain-q4-issue":
        validate = _validator("tinybrain_q4_issue_log", "tinybrain_packed_kernels/q4_issue_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sd-concurrent":
        validate = _validator("tinybrain_sd_concurrent_log",
                              "tinybrain_staged_native/sd_concurrent_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sd-sizes":
        validate = _validator("tinybrain_sd_sizes_log",
                              "tinybrain_staged_native/sd_sizes_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sd-edges":
        validate = _validator("tinybrain_sd_edges_log",
                              "tinybrain_staged_native/sd_edges_receipt.py")
        return validate(relevant, physical=physical)
    sd_fresh_validators = {
        "tinybrain-sd-fresh": "validate",
        "tinybrain-sd-lean": "validate_lean",
        "tinybrain-sd-bands": "validate_bands",
        "tinybrain-sd-gap": "validate_gap",
    }
    if fixture in sd_fresh_validators:
        entry = sd_fresh_validators[fixture]
        validate = _validator("tinybrain_sd_fresh_log",
                              "tinybrain_staged_native/sd_fresh_receipt.py", entry)
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sd-probe":
        validate = _validator("tinybrain_sd_probe_log",
                              "tinybrain_staged_native/sd_probe_receipt.py")
        return validate(relevant, physical=physical)
    if fixture in JOINT_WHOLE_V6_TOKEN_COST_FIXTURES:
        validate = _validator("tinybrain_whole_v6_cost_log",
                              "tinybrain_staged_native/whole_v6_cost_receipt.py",
                              entry="validate_token_cost")
        return validate(relevant, physical=physical, rom_zhash=rom_zhash, fixture=fixture)
    if fixture in (JOINT_WHOLE_V6_COST_FIXTURE, JOINT_WHOLE_V6_CONTROLLER_COST_FIXTURE,
                   JOINT_WHOLE_V6_CONTROLLER_PAIR_FIXTURE):
        paired = fixture == JOINT_WHOLE_V6_CONTROLLER_PAIR_FIXTURE
        if paired != (rom_zhash == JOINT_WHOLE_V6_CONTROLLER_PAIR_ROM):
            raise ValueError("COST fixture and linked ROM disagree")
        validate = _validator("tinybrain_whole_v6_cost_log",
                              "tinybrain_staged_native/whole_v6_cost_receipt.py")
        result = validate(relevant, physical=physical, rom_zhash=rom_zhash)
        if ("controller" in result["phases"][0]) != (fixture != JOINT_WHOLE_V6_COST_FIXTURE):
            raise ValueError("COST fixture and linked ROM disagree")
        return result
    if fixture in (JOINT_WHOLE_V6_EVENTS_FIXTURE, JOINT_WHOLE_V6_EVENTS_WIDE_FIXTURE,
                   JOINT_WHOLE_V6_Q6D_EVENTS_FIXTURE, JOINT_WHOLE_V6_Q6D_CONTROL_EVENTS_FIXTURE,
                   *JOINT_WHOLE_V6_QUEUE_EVENTS_FIXTURES):
        validate = _validator("tinybrain_whole_v6_events_log",
                              "tinybrain_staged_native/whole_v6_events_receipt.py")
        return validate(relevant, physical=physical, rom_zhash=rom_zhash, fixture=fixture)
    if fixture in ("tinybrain-prompt33-ready16", "tinybrain-prompt33-ready32"):
        validate = _validator("tinybrain_ready_window_log",
                              "tinybrain_staged_native/ready_window_receipt.py")
        return validate(relevant, physical=physical, rom_zhash=rom_zhash, fixture=fixture)
    if fixture in ("tinybrain-prompt33-totals16", "tinybrain-prompt33-totals32"):
        validate = _validator("tinybrain_ready_totals_log",
                              "tinybrain_staged_native/ready_totals_receipt.py")
        return validate(relevant, physical=physical, rom_zhash=rom_zhash, fixture=fixture)
    if fixture in JOINT_WHOLE_V6_OBSERVATION_FIXTURES:
        profile = None
        if fixture == "tinybrain-router-prep-profile":
            decode_profile = _validator("tinybrain_cpu_profile_log",
                                        "tinybrain_staged_native/cpu_profile_receipt.py",
                                        entry="decode")
            relevant, profile = decode_profile(relevant)
        window = None
        scope = {"tinybrain-router-prep-attn6": "attention",
                 "tinybrain-router-prep-pack6": "packed",
                 "tinybrain-router-prep-pi6": "pi"}.get(fixture)
        if scope is not None:
            decode_window = _validator("tinybrain_cpu_window_log",
                                       "tinybrain_staged_native/cpu_window_receipt.py",
                                       entry="decode")
            relevant, window = decode_window(relevant, scope=scope)
        handoff = None
        if fixture in QW_HANDOFF_LANDINGS:
            decode_handoff = _validator("tinybrain_qw_handoff_log",
                                        "tinybrain_staged_native/qw_handoff_receipt.py",
                                        entry="decode")
            relevant, handoff = decode_handoff(
                relevant, expected_landings=QW_HANDOFF_LANDINGS[fixture])
        ap = None
        if fixture in AP_MODES:
            if not relevant or relevant[-1] not in terminals(fixture):
                raise ValueError("invalid AP terminal")
            steps = int(relevant[-1].split(",")[3].removeprefix("steps="))
            validate_ap = _validator("tinybrain_ap_log", "tinybrain_packed_kernels/ap_receipt.py")
            ap = validate_ap(relevant, AP_MODES[fixture], steps)
            relevant = ap["clean_lines"]
        validate = _validator("tinybrain_plan_observation_log",
                              "tinybrain_staged_native/plan_observation.py")
        result = validate(relevant, physical=physical, rom_zhash=rom_zhash, fixture=fixture)
        if ap is not None:
            result["attention_prep"] = ap["rows"]
        if profile is not None:
            result["cpu_profile"] = profile
        if window is not None:
            result["cpu_window"] = window
        if handoff is not None:
            result["qw_handoff"] = handoff
        return result
    if fixture in (JOINT_WHOLE_V6_SPLIT_FIXTURE, JOINT_WHOLE_V6_REBOUND_FIXTURE):
        entry = "validate_rebound" if fixture == JOINT_WHOLE_V6_REBOUND_FIXTURE else "validate_split"
        validate = _validator("tinybrain_joint_whole_v6_log",
                              "tinybrain_staged_native/joint_whole_v6_receipt.py",
                              entry=entry)
        return validate(relevant, physical=physical, rom_zhash=rom_zhash)
    if fixture in JOINT_WHOLE_V6_FIXTURES:
        validate = _validator("tinybrain_joint_whole_v6_log",
                              "tinybrain_staged_native/joint_whole_v6_receipt.py")
        if fixture == JOINT_WHOLE_V6_STRICT_FIXTURE:
            return validate(relevant, physical=physical, rom_zhash=rom_zhash, cold=True, strict=True)
        return validate(relevant, physical=physical, rom_zhash=rom_zhash,
                        cold=fixture == JOINT_WHOLE_V6_COLD_FIXTURE)
    if fixture in JOINT_DECISION_LANDINGS:
        validate = _validator("tinybrain_joint_decision_log",
                              "tinybrain_staged_native/joint_decision_receipt.py")
        if fixture in JOINT_DECISION_OFFSETS:
            return validate(relevant, physical=physical, landings=2, rom_zhash=rom_zhash,
                            offset=JOINT_DECISION_OFFSETS[fixture])
        return validate(relevant, physical=physical,
                        landings=JOINT_DECISION_LANDINGS[fixture], rom_zhash=rom_zhash)
    if fixture in JOINT_SESSION_TAGS:
        validate = _validator("tinybrain_joint_session_log",
                              "tinybrain_staged_native/joint_session_receipt.py")
        return validate(relevant, physical=physical)
    if fixture in CHECKPOINTS:
        _, module, source = CHECKPOINTS[fixture]
        return _validator(module, "v6_grouped_checkpoint/" + source)(relevant, physical=physical)
    if fixture == "tinybrain-expert-roll":
        validate = _validator("tinybrain_expert_list_log",
                              "tinybrain_staged_native/expert_list_receipt.py")
        return validate(relevant, physical=physical, roll=True)
    if fixture == "tinybrain-pi-tight":
        validate = _validator("tinybrain_pi_tight_log", "tinybrain_pi_tight/check_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-pi-packed":
        validate = _validator("tinybrain_pi_packed_log", "tinybrain_pi_tight/packed_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-timed":
        validate = _validator("tinybrain_packed_timed_log", "tinybrain_packed_timed/check_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-overlap":
        validate = _validator("tinybrain_packed_overlap_log", "tinybrain_packed_timed/overlap_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-dependent":
        validate = _validator("tinybrain_packed_dependent_log", "tinybrain_packed_timed/dependent_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-cache":
        validate = _validator("tinybrain_packed_cache_log", "tinybrain_packed_timed/cache_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-control":
        validate = _validator("tinybrain_packed_control_log", "tinybrain_packed_timed/control_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-rate":
        validate = _validator("tinybrain_packed_rate_log", "tinybrain_packed_timed/rate_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-waits":
        validate = _validator("tinybrain_packed_waits_log", "tinybrain_packed_timed/wait_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-gate":
        validate = _validator("tinybrain_packed_gate_log", "tinybrain_packed_timed/gate_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-prepare":
        validate = _validator("tinybrain_packed_prepare_log", "tinybrain_packed_timed/prepare_receipt.py")
        return validate(relevant, physical=physical)
    if fixture in ("tinybrain-sync-gate", "tinybrain-sync-head", "tinybrain-sync-value", "tinybrain-sync-down"):
        validate = _validator("tinybrain_sync_log", "tinybrain_packed_timed/sync_receipt.py")
        if fixture == "tinybrain-sync-value":
            return validate(relevant, physical=physical, value=True)
        if fixture == "tinybrain-sync-down":
            return validate(relevant, physical=physical, down=True)
        return validate(relevant, physical=physical, head=fixture == "tinybrain-sync-head")
    if fixture == "tinybrain-sync-swiglu":
        validate = _validator("tinybrain_swiglu_log", "tinybrain_packed_timed/swiglu_receipt.py")
        return validate(relevant, physical=physical)
    if fixture in ("tinybrain-sync-fanout", "tinybrain-sync-reacquire"):
        validate = _validator("tinybrain_fanout_log", "tinybrain_packed_timed/fanout_receipt.py")
        return validate(relevant, physical=physical, reacquire=fixture == "tinybrain-sync-reacquire")
    if fixture == "tinybrain-sync-profile":
        validate = _validator("tinybrain_sync_profile_log", "tinybrain_packed_timed/profile_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sync-order":
        validate = _validator("tinybrain_sync_order_log", "tinybrain_packed_timed/order_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sync-pairs":
        validate = _validator("tinybrain_sync_pairs_log", "tinybrain_packed_timed/pairs_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sync-fold":
        validate = _validator("tinybrain_sync_fold_log", "tinybrain_packed_timed/fold_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sync-router":
        validate = _validator("tinybrain_router_log", "tinybrain_packed_timed/router_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-staged-gate":
        validate = _validator("tinybrain_staged_log", "tinybrain_packed_timed/staged_receipt.py")
        return validate(relevant, physical=physical)
    if fixture in {"tinybrain-staged-share", "tinybrain-staged-use"}:
        validate = _validator("tinybrain_share_log", "tinybrain_packed_timed/share_receipt.py")
        return validate(relevant, physical=physical, consumer=fixture == "tinybrain-staged-use")
    if fixture == "tinybrain-staged-pair":
        validate = _validator("tinybrain_pair_log", "tinybrain_packed_timed/pair_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-staged-native":
        validate = _validator("tinybrain_staged_native_log", "tinybrain_staged_native/receipt.py")
        return validate(relevant, physical=physical)
    if fixture in ("tinybrain-staged-mixed-head", "tinybrain-staged-mixed-all",
                   "tinybrain-staged-route", *STAGED_SERIES_TAGS):
        _validator("tinybrain_staged_mixed_log", "tinybrain_staged_native/mixed_receipt.py")
        _validator("tinybrain_staged_mixed_trace_log", "tinybrain_staged_native/mixed_trace_receipt.py")
        validate = _validator("tinybrain_staged_mixed_head_log", "tinybrain_staged_native/projection_receipt.py")
        if fixture == "tinybrain-staged-mixed-all":
            validate = _validator("tinybrain_staged_mixed_all_log", "tinybrain_staged_native/all_receipt.py")
        if fixture in STAGED_SERIES_TAGS:
            validate = _validator("tinybrain_staged_three_log", "tinybrain_staged_native/three_receipt.py")
        expert_residency = fixture in ("tinybrain-staged-resident-expert",
                                       "tinybrain-staged-resident-frequency",
                                       "tinybrain-staged-resident-sigmoid",
                                       "tinybrain-staged-resident-follow",
                                       "tinybrain-planned-resident",
                                       *RESIDENT_B10_TAGS)
        head_pi = fixture in HEAD_PI_TAGS
        down_ahead = head_pi or fixture in DOWN_AHEAD_TAGS
        ahead = down_ahead or fixture in ("tinybrain-ahead-active", "tinybrain-ahead-serial")
        joint_homes = fixture == "tinybrain-joint-homes"
        joint_b10 = fixture in JOINT_B10_TAGS
        joint_fill = joint_b10 or fixture in JOINT_FILL_TAGS
        joint_carry = joint_fill or fixture == "tinybrain-joint-carry"
        joint_strip = fixture in JOINT_STRIP_TAGS
        strip_cache = fixture in STRIP_CACHE_TAGS
        scale_cache = strip_cache or fixture in SCALE_CACHE_TAGS
        down_cache = fixture in DOWN_CACHE_TAGS
        down_pages = joint_strip or scale_cache or down_cache or fixture in DOWN_PAGES_TAGS
        joint_pages = down_pages or fixture in JOINT_PAGES_TAGS
        joint_trace = fixture == "tinybrain-joint-trace"
        joint_cache = fixture in JOINT_CACHE_TAGS
        expert_pi = fixture in EXPERT_PI_TAGS
        joint_ring_pi = fixture in JOINT_RING_PI_TAGS
        joint_mixed_issue = fixture in JOINT_MIXED_ISSUE_TAGS
        joint_ring = joint_ring_pi or joint_mixed_issue or fixture in JOINT_RING_TAGS
        joint_attention = (joint_pages or joint_trace or joint_cache or expert_pi
                           or joint_ring or fixture in JOINT_ATTENTION_TAGS or fixture in JOINT_ADDRESS_CLOCK)
        joint_placement = joint_attention or joint_homes or joint_carry or fixture == "tinybrain-joint-placement"
        joint_guest = joint_placement or fixture == "tinybrain-joint-guest"
        fixed_slots = ahead or joint_guest or fixture == "tinybrain-fixed-slots"
        attention_residency = expert_residency or fixed_slots or fixture in (
            "tinybrain-staged-resident-attention", "tinybrain-live-resident", "tinybrain-live-cold",
            "tinybrain-compiled-resident", "tinybrain-live-slots")
        if attention_residency or fixture == "tinybrain-staged-resident":
            validate = _validator("tinybrain_staged_resident_log", "tinybrain_staged_native/resident_receipt.py")
        if attention_residency:
            validate = _validator("tinybrain_staged_resident_attention_log",
                                  "tinybrain_staged_native/resident_attention_receipt.py")
        if fixture in ("tinybrain-live-resident", "tinybrain-live-cold", "tinybrain-compiled-resident"):
            validate = _validator("tinybrain_live_resident_log",
                                  "tinybrain_staged_native/live_resident_receipt.py")
        if fixture == "tinybrain-live-cold":
            validate = _validator("tinybrain_live_cold_log",
                                  "tinybrain_staged_native/live_cold_receipt.py")
        if fixed_slots or fixture == "tinybrain-live-slots":
            validate = _validator("tinybrain_live_slots_log",
                                  "tinybrain_staged_native/live_slots_receipt.py")
        if fixed_slots:
            validate = _validator("tinybrain_fixed_slots_log",
                                  "tinybrain_staged_native/fixed_slots_receipt.py")
        if joint_guest:
            validate = _validator("tinybrain_joint_guest_log", "tinybrain_staged_native/joint_receipt.py")
        if joint_placement:
            validate = _validator("tinybrain_joint_placement_log",
                                  "tinybrain_staged_native/joint_placement_receipt.py")
        if joint_attention:
            if fixture in JOINT_ADDRESS_CLOCK:
                tag, build = JOINT_ADDRESS_CLOCK[fixture]
                validate = _validator("tinybrain_joint_attention_log",
                                      "tinybrain_staged_native/joint_attention_receipt.py", "validate_attention")
                return validate(relevant, physical=physical, active=True, tag=tag, build=build)
            validate = _validator("tinybrain_joint_attention_log",
                                  "tinybrain_staged_native/joint_attention_receipt.py")
            if joint_ring:
                if fixture in ROLLING_CACHE_TAGS:
                    validate = _validator("tinybrain_rolling_cache_log",
                                          "tinybrain_staged_native/rolling_cache_receipt.py")
                    return validate(relevant, physical=physical, scale=ROLLING_CACHE_TAGS[fixture] == "TBKS")
                if joint_mixed_issue:
                    _validator("tinybrain_joint_ring_log", "tinybrain_staged_native/joint_ring_receipt.py")
                    validate = _validator("tinybrain_joint_mixed_issue_log",
                                          "tinybrain_staged_native/mixed_issue_receipt.py")
                    return validate(relevant, physical=physical, active=JOINT_MIXED_ISSUE_TAGS[fixture] == "TBMS")
                if joint_ring_pi:
                    validate = _validator("tinybrain_joint_ring_log",
                                          "tinybrain_staged_native/joint_ring_receipt.py", "validate_pi")
                    return validate(relevant, physical=physical, active=JOINT_RING_PI_TAGS[fixture] == "TBR1")
                validate = _validator("tinybrain_joint_ring_log",
                                      "tinybrain_staged_native/joint_ring_receipt.py")
                return validate(relevant, physical=physical, active=JOINT_RING_TAGS[fixture] == "TBRW")
            if expert_pi:
                validate = _validator("tinybrain_expert_pi_log",
                                      "tinybrain_staged_native/expert_pi_receipt.py")
                return validate(relevant, physical=physical, active=EXPERT_PI_TAGS[fixture] == "TBXE")
            if joint_cache:
                validate = _validator("tinybrain_joint_cache_log",
                                      "tinybrain_staged_native/joint_cache_receipt.py")
                return validate(relevant, physical=physical, indexed=JOINT_CACHE_TAGS[fixture] == "TBCX")
            if joint_trace:
                validate = _validator("tinybrain_joint_trace_log",
                                      "tinybrain_staged_native/joint_trace_receipt.py")
                return validate(relevant, physical=physical)
            if joint_pages:
                validate = _validator("tinybrain_joint_pages_log",
                                      "tinybrain_staged_native/joint_pages_receipt.py")
                if down_pages:
                    validate = _validator("tinybrain_down_pages_log",
                                          "tinybrain_staged_native/down_pages_receipt.py")
                    if down_cache or scale_cache:
                        _validator("tinybrain_joint_cache_log",
                                   "tinybrain_staged_native/joint_cache_receipt.py")
                        validate = _validator("tinybrain_down_cache_log",
                                              "tinybrain_staged_native/down_cache_receipt.py")
                        if down_cache:
                            return validate(relevant, physical=physical,
                                            indexed=DOWN_CACHE_TAGS[fixture] == "TBDX")
                        validate = _validator("tinybrain_scale_cache_log",
                                              "tinybrain_staged_native/scale_cache_receipt.py")
                        if strip_cache:
                            return validate(relevant, physical=physical,
                                            scale=STRIP_CACHE_TAGS[fixture] == "TB4T", strip=True)
                        return validate(relevant, physical=physical, scale=SCALE_CACHE_TAGS[fixture] == "TBZT")
                    if joint_strip:
                        validate = _validator("tinybrain_joint_strip_log",
                                              "tinybrain_staged_native/joint_strip_receipt.py")
                        return validate(relevant, physical=physical, active=JOINT_STRIP_TAGS[fixture] == "TB4S")
                    return validate(relevant, physical=physical, active=DOWN_PAGES_TAGS[fixture] == "TBDE")
                timed = fixture in TIMED_JOINT_PAGES_TAGS
                active = JOINT_PAGES_TAGS[fixture] in ("TBJY", "TBY2")
                if timed:
                    return validate(relevant, physical=physical, active=active, timed=True)
                return validate(relevant, physical=physical, active=active)
            return validate(relevant, physical=physical, active=JOINT_ATTENTION_TAGS[fixture] == "TBJA")
        if joint_homes:
            validate = _validator("tinybrain_joint_homes_log",
                                  "tinybrain_staged_native/joint_homes_receipt.py")
        if joint_carry:
            validate = _validator("tinybrain_joint_carry_log",
                                  "tinybrain_staged_native/joint_carry_receipt.py")
        if joint_fill:
            validate = _validator("tinybrain_joint_fill_log",
                                  "tinybrain_staged_native/joint_fill_receipt.py")
            if joint_b10:
                validate = _validator("tinybrain_joint_b10_log",
                                      "tinybrain_staged_native/joint_b10_receipt.py")
                tag = JOINT_B10_TAGS[fixture]
                return validate(relevant, physical=physical, active=tag == "TBJZ", moved=tag == "TBJM")
            return validate(relevant, physical=physical, active=JOINT_FILL_TAGS[fixture] == "TBJF")
        if ahead:
            validate = _validator("tinybrain_ahead_log", "tinybrain_staged_native/ahead_receipt.py")
            if down_ahead:
                validate = _validator("tinybrain_down_ahead_log", "tinybrain_staged_native/down_ahead_receipt.py")
                if head_pi:
                    validate = _validator("tinybrain_head_pi_log", "tinybrain_staged_native/head_pi_receipt.py")
                    return validate(relevant, physical=physical, active=HEAD_PI_TAGS[fixture] == "TBPH")
                return validate(relevant, physical=physical, active=DOWN_AHEAD_TAGS[fixture] == "TBDH")
            return validate(relevant, physical=physical, active=fixture == "tinybrain-ahead-active")
        if fixture == "tinybrain-compiled-resident":
            validate = _validator("tinybrain_compiled_resident_log",
                                  "tinybrain_staged_native/compiled_resident_receipt.py")
        if expert_residency:
            validate = _validator("tinybrain_staged_resident_expert_log",
                                  "tinybrain_staged_native/resident_expert_receipt.py")
        if fixture in ("tinybrain-staged-resident-frequency", "tinybrain-staged-resident-follow",
                       "tinybrain-staged-resident-sigmoid", "tinybrain-planned-resident"):
            validate = _validator("tinybrain_staged_resident_frequency_log",
                                  "tinybrain_staged_native/resident_frequency_receipt.py")
        if fixture == "tinybrain-staged-resident-sigmoid":
            validate = _validator("tinybrain_staged_resident_sigmoid_log",
                                  "tinybrain_staged_native/resident_sigmoid_receipt.py")
        if fixture == "tinybrain-staged-resident-follow":
            validate = _validator("tinybrain_staged_resident_follow_log",
                                  "tinybrain_staged_native/resident_follow_receipt.py")
        if fixture == "tinybrain-planned-resident":
            validate = _validator("tinybrain_planned_resident_log",
                                  "tinybrain_staged_native/planned_resident_receipt.py")
        if fixture in RESIDENT_B10_TAGS:
            result = _validator("tinybrain_staged_resident_b10_log",
                                "tinybrain_staged_native/resident_b10_receipt.py")(relevant, physical=physical)
            if result["terminal"] not in terminals(fixture):
                raise ValueError("b10 receipt does not match selected guest")
            return result
        if fixture == "tinybrain-staged-route":
            validate = _validator("tinybrain_staged_route_log", "tinybrain_staged_native/route_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-staged-mixed-trace":
        _validator("tinybrain_staged_mixed_log", "tinybrain_staged_native/mixed_receipt.py")
        validate = _validator("tinybrain_staged_mixed_trace_log", "tinybrain_staged_native/mixed_trace_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-staged-mixed-direct":
        _validator("tinybrain_staged_mixed_log", "tinybrain_staged_native/mixed_receipt.py")
        validate = _validator("tinybrain_staged_mixed_direct_log", "tinybrain_staged_native/mixed_direct_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-staged-mixed":
        validate = _validator("tinybrain_staged_mixed_log", "tinybrain_staged_native/mixed_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-staged-direct":
        _validator("tinybrain_staged_native_log", "tinybrain_staged_native/receipt.py")
        validate = _validator("tinybrain_staged_direct_log", "tinybrain_staged_native/direct_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sync-weights":
        _validator("tinybrain_bound_log", "tinybrain_packed_timed/bound_receipt.py")
        validate = _validator("tinybrain_weights_log", "tinybrain_packed_timed/weights_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sync-direct":
        _validator("tinybrain_bound_log", "tinybrain_packed_timed/bound_receipt.py")
        validate = _validator("tinybrain_direct_log", "tinybrain_packed_timed/direct_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-sync-bound":
        validate = _validator("tinybrain_bound_log", "tinybrain_packed_timed/bound_receipt.py")
        return validate(relevant, physical=physical)
    if fixture in ("tinybrain-sync-landing", "tinybrain-sync-lease"):
        validate = _validator("tinybrain_landing_log", "tinybrain_packed_timed/landing_receipt.py")
        return validate(relevant, physical=physical, lease=fixture == "tinybrain-sync-lease")
    if fixture in ("tinybrain-sync-expert", "tinybrain-sync-trim", "tinybrain-sync-select"):
        validate = _validator("tinybrain_sync_expert_log", "tinybrain_packed_timed/sync_expert_receipt.py")
        if fixture == "tinybrain-sync-trim":
            return validate(relevant, physical=physical, trim=True)
        if fixture == "tinybrain-sync-select":
            return validate(relevant, physical=physical, selective=True)
        return validate(relevant, physical=physical)
    if fixture in ("tinybrain-packed-expert", "tinybrain-packed-expert-half",
                   "tinybrain-packed-expert-cache", "tinybrain-packed-expert-half-cache"):
        validate = _validator("tinybrain_packed_expert_log", "tinybrain_packed_timed/expert_receipt.py")
        return validate(relevant, physical=physical,
                        half=fixture in ("tinybrain-packed-expert-half", "tinybrain-packed-expert-half-cache"),
                        selective=fixture.endswith("-cache"))
    if fixture == "tinybrain-packed-max":
        validate = _validator("tinybrain_packed_max_log", "tinybrain_packed_timed/max_receipt.py")
        return validate(relevant, physical=physical)
    if fixture == "tinybrain-packed-attention-timed":
        validate = _validator("tinybrain_packed_attention_timed_log", "tinybrain_packed_timed/attention_receipt.py")
        return validate(relevant, physical=physical)
    if fixture in ("tinybrain-cpu-core", "tinybrain-cpu-live"):
        validate = _validator("tinybrain_cpu_donors_log", "tinybrain_cpu_donors/check_receipt.py")
        return validate(relevant, physical=physical, live=fixture == "tinybrain-cpu-live")
    if fixture == "tinybrain-affine-usb":
        validate = _validator("tinybrain_affine_usb_log", "tinybrain_affine_usb/validate_receipt.py")
        return validate(text, "usb" if physical else "fallback")
    if fixture == "tinybrain-fast-close":
        return tinybrain_fast_close_log.verify(relevant)
    if fixture == "tinybrain-answer":
        return tinybrain_answer_log.verify(relevant)
    if fixture == "tinybrain-answer-fast":
        return tinybrain_answer_log.verify_fast(relevant)
    if fixture == "tinybrain-answer-overlap":
        return tinybrain_answer_log.verify_overlap(relevant)
    if fixture == "tinybrain-sd-trace":
        return tinybrain_sd_trace_log.verify(relevant)
    if fixture == "tinybrain-token-trace":
        return tinybrain_token_trace_log.verify(relevant)
    if fixture == "tinybrain-answer-serial":
        return tinybrain_answer_log.verify_serial(relevant)
    if fixture == "tinybrain-answer-q4":
        return tinybrain_answer_log.verify_q4(relevant)
    if fixture == "tinybrain-inventory":
        return tinybrain_inventory_log.verify(relevant, rejected=rejected_inventory)
    if fixture == "tinybrain-paths":
        return tinybrain_inventory_log.verify(relevant, rejected=rejected_inventory, paths=True)
    if not relevant or relevant[-1] not in terminals(fixture):
        raise ValueError("missing or incorrect terminal")
    if fixture == "tinybrain-q4-bands":
        return tinybrain_q4_bands_log.verify(relevant)
    if fixture == "tinybrain-staging":
        return tinybrain_staging_log.verify(relevant)
    if fixture == "tinybrain-stage-fast":
        return tinybrain_staging_log.verify_fast(relevant)
    if fixture == "joint":
        return sc64_joint_log.verify(relevant)
    if fixture == "pi-placement":
        return sc64_placement_log.verify(relevant)
    if fixture == "pi-scanout":
        return sc64_placement_log.verify(relevant, high_frame=True)
    if fixture == "pi-wide":
        return sc64_wide_log.verify(relevant)
    if fixture == "pi-combine":
        return sc64_combine_log.verify(relevant)
    if fixture == "pi-crossing":
        return sc64_crossing_log.verify(relevant)
    if fixture == "pi-issue":
        return sc64_issue_log.verify(relevant)
    if fixture == "sol5-submit":
        return sol5_submit_log.verify(relevant)
    if fixture == "v6-attention":
        return v6_attention_log.verify(relevant)
    if fixture == "v6-attention-append":
        return v6_attention_append_log.verify(relevant)
    if fixture == "v6-attention-tiles":
        return v6_attention_append_log.verify_tiles(relevant)
    if fixture == "v6-position-append":
        return v6_position_append_log.verify(relevant)
    if fixture == "v6-consumer":
        return v6_consumer_log.verify(relevant)
    if fixture == "v6-consumer-pi":
        return v6_consumer_pi_log.verify(relevant)
    if fixture == "v6-consumer-count":
        return v6_consumer_pi_log.verify(relevant, count_probe=True)
    if fixture == "v6-consumer-stream":
        return v6_consumer_stream_log.verify(relevant)
    if fixture == "v6-bank-pi":
        return v6_bank_pi_log.verify(relevant)
    if fixture == "v6-activation-carry":
        return v6_activation_carry_log.verify(relevant)
    if fixture == "v6-split-checkpoint":
        return v6_split_checkpoint_log.verify(relevant)
    if fixture == "v6-gate48":
        return v6_gate48_log.verify(relevant)
    if fixture in ("v6-k3-stripe", "v6-k3-color"):
        return v6_k3_stripe_log.verify(relevant, color=fixture == "v6-k3-color")
    if fixture in ("v6-qkv-train", "v6-qkv-train-scheduled"):
        return v6_qkv_train_log.verify(relevant, scheduled=fixture == "v6-qkv-train-scheduled")
    if fixture == "v6-qkv-owned":
        return v6_qkv_owned_log.verify(relevant)
    if fixture == "v6-qkv-layer":
        return v6_qkv_layer_log.verify(relevant)
    if fixture == "v6-qkv-wide":
        return v6_qkv_layer_log.verify_variant(relevant, "V6QW")
    if fixture == "v6-qkv-reduce":
        return v6_qkv_layer_log.verify_variant(relevant, "V6QR")
    if fixture == "v6-qkv-context":
        return v6_qkv_context_log.verify(relevant)
    if fixture == "v6-qkv-distribution":
        return v6_qkv_context_log.verify(relevant, distribution=True)
    if fixture == "v6-qkv-concurrent":
        return v6_qkv_layer_log.verify(relevant, concurrent=True)
    if fixture in ("v6-logical-order", "v6-rank-transition"):
        return v6_logical_order_log.verify(relevant, transition=fixture == "v6-rank-transition")
    if fixture == "v6-scale-real":
        return v6_scale_real_log.verify(relevant)
    if fixture == "v6-prefill-pair":
        return v6_prefill_pair_log.verify(relevant)
    if fixture == "v6-head-pipeline":
        return v6_head_pipeline_log.verify(relevant)
    if fixture == "v6-head-signed-stream":
        return v6_head_signed_stream_log.verify(relevant)
    if fixture == "v6-head-sd":
        return v6_head_sd_log.verify(relevant)
    if fixture == "v6-signed-pi":
        return v6_signed_pi_log.verify(relevant)
    if fixture == "v6-body-scale":
        return v6_body_scale_log.verify(relevant)
    if fixture == "v6-value-q8":
        return v6_value_q8_log.verify(relevant)
    if fixture == "v6-value-multi":
        return v6_value_q8_log.verify(relevant, multi=True)
    if fixture == "v6-value-decode":
        return v6_value_q8_log.verify_decode(relevant)
    if fixture == "v6-value-ordered":
        return v6_value_q8_log.verify_ordered(relevant)
    if fixture == "v6-value-block":
        return v6_value_q8_log.verify_block(relevant)
    if fixture == "v6-value-exact32":
        return v6_value_q8_log.verify_exact32(relevant)
    if fixture == "v6-value-prompt":
        return v6_value_q8_log.verify_prompt(relevant)
    if fixture == "v6-value-exact-pair":
        return v6_value_q8_log.verify_pair(relevant)
    if fixture == "v6-value-pipeline":
        return v6_value_pipeline_log.verify(relevant)
    if fixture == "v6-value-rsp":
        return v6_value_rsp_log.verify(relevant)
    if fixture == "v6-value-a12":
        return v6_value_rsp_log.verify(relevant, a12=True)
    if fixture == "haidass-acc":
        return haidass_acc_log.verify(relevant)
    if fixture == "v6-early-router":
        return v6_early_router_log.verify(relevant)
    if fixture == "v6-router-layout":
        return v6_early_router_log.verify(relevant, layout=True)
    if fixture == "v6-router-hint":
        return v6_early_router_log.verify_hint(relevant)
    if fixture == "v6-hint-landing":
        return v6_early_router_log.verify_landing(relevant)
    if fixture == "haidass-acc-family":
        return haidass_acc_family_log.verify(relevant)
    if fixture == "haidass-acc-active":
        return haidass_acc_active_log.verify(relevant)
    if fixture == "haidass-prefix-row":
        return haidass_acc_active_log.verify(relevant, prefix_row=True)
    if fixture == "haidass-prefix-panel":
        return haidass_acc_active_log.verify_panel(relevant)
    if fixture == "haidass-qkv-reuse":
        return haidass_qkv_reuse_log.verify(relevant)
    if fixture == "haidass-row-pair":
        return haidass_row_pair_log.verify(relevant)
    if fixture == "haidass-pair-active":
        return haidass_row_pair_log.verify_active(relevant)
    if fixture == "haidass-gate-sweep":
        return haidass_gate_sweep_log.verify(relevant)
    if fixture == "haidass-consecutive-gate":
        return haidass_consecutive_gate_log.verify(relevant)
    if fixture == "haidass-pi-reissue":
        return haidass_pi_reissue_log.verify(relevant)
    if fixture == "haidass-vocab-window":
        return haidass_vocab_window_log.verify(relevant)
    if fixture == "haidass-vocab-pipeline":
        return haidass_vocab_pipeline_log.verify(relevant)
    if fixture == "haidass-vocab-sum":
        return haidass_vocab_sum_log.verify(relevant)
    if fixture == "haidass-h6-window":
        return haidass_h6_window_log.verify(relevant)
    if fixture in ("v6-head-stream", "v6-head-bounded"):
        return v6_head_stream_log.verify(relevant, bounded=fixture == "v6-head-bounded")
    if fixture == "v6-head-scales":
        return v6_head_stream_log.verify(relevant, scales=True)
    if fixture == "v6-head-dual":
        return v6_head_stream_log.verify(relevant, dual=True)
    if fixture == "packet-scope":
        return q8_scope_log.verify(relevant)
    if fixture in ("issue", "packet"):
        return q8_issue_log.verify(relevant, packet=fixture == "packet")
    if fixture in ("pi", "phase", "mixed", "anchor", "dither", "holdout"):
        return q8_pi_log.verify(relevant, phase=fixture == "phase", mixed=fixture == "mixed",
                                anchor=fixture == "anchor", dither=fixture == "dither",
                                holdout=fixture == "holdout")
    if fixture == "engine":
        return q8_sd_engine.verify(relevant)
    if fixture in ("sd-restart", "sd-phase", "sd-phase-cross", "sd-phase-split", "sd-phase-holdout"):
        return q8_sd_restart.verify(relevant, phase=fixture == "sd-phase", crossed=fixture == "sd-phase-cross",
                                    split=fixture == "sd-phase-split", holdout=fixture == "sd-phase-holdout")
    if fixture in ("sd-watch", "sd-scan", "sd-retire"):
        return q8_sd_stream.verify_watch(relevant, scan=fixture != "sd-watch", retire=fixture == "sd-retire")
    if fixture in ("sd-gated-watch", "sd-gated-look-watch"):
        return q8_sd_stream.verify_gated_watch(relevant, active=fixture == "sd-gated-look-watch")
    if fixture == "sd-tail-release":
        return q8_sd_stream.verify_gated_watch(relevant, release=True)
    if fixture == "sd-bridge":
        return q8_sd_stream.verify_gated_watch(relevant, bridge=True)
    if fixture == "sd-mid":
        return q8_sd_stream.verify_gated_watch(relevant, mid=True)
    if fixture == "sd-chain":
        return q8_sd_duo.verify_chain(relevant)
    if fixture == "sd-chain-watch":
        return q8_sd_stream.verify_chain_watch(relevant)
    if fixture == "sd-chain-slots":
        return q8_sd_duo.verify_chain(relevant, slots=True)
    if fixture == "sd-chain-length":
        return q8_sd_duo.verify_chain(relevant, length=True)
    if fixture == "sd-chain-tile":
        return q8_sd_duo.verify_chain(relevant, tile=True)
    if fixture == "sd-chain-tile-watch":
        return q8_sd_stream.verify_chain_watch(relevant, tile=True)
    if fixture == "sd-chain-probe":
        return q8_sd_duo.verify_chain(relevant, probes=True)
    if fixture == "sd-chain-hot":
        return q8_sd_duo.verify_chain(relevant, hot=True)
    if fixture == "sd-chain-partition":
        return q8_sd_stream.verify_chain_watch(relevant, partition=True)
    if fixture == "sd-chain-phase":
        return q8_sd_stream.verify_chain_watch(relevant, phase_cuts=True)
    if fixture == "sd-chain-distinct":
        return q8_sd_stream.verify_chain_watch(relevant, distinct=True)
    if fixture == "sd-chain-balance":
        return q8_sd_duo.verify_chain(relevant, balance=True)
    if fixture == "sd-chain-resident":
        return q8_sd_duo.verify_chain(relevant, resident=True)
    if fixture == "sd-chain-prefix":
        return q8_sd_duo.verify_chain(relevant, prefix=True)
    if fixture in ("sd-handoff","sd-rank"):
        return q8_sd_duo.verify_chain(relevant, handoff=q8_handoff_log, rank=fixture == "sd-rank")
    if fixture == "sd-rank-watch":
        return q8_sd_stream.verify_rank_watch(relevant, q8_handoff_log)
    if fixture in ("sd-depth", "sd-long", "sd-choice", "sd-range", "sd-table"):
        return q8_sd_duo.verify_chain(relevant, handoff=q8_handoff_log, depth_sweep=True,
                                      long_first=fixture=="sd-long", choice=fixture=="sd-choice",
                                      range_release=fixture=="sd-range", table=fixture=="sd-table")
    if fixture == "sd-chain-resident-watch":
        return q8_sd_stream.verify_chain_watch(relevant, resident=True)
    if fixture == "sd-chain-all-hot":
        return q8_sd_duo.verify_chain(relevant, all_hot=True)
    if fixture in ("sd-place", "sd-cross", "sd-factor"):
        return q8_sd_place.verify(relevant, crossed=fixture == "sd-cross", factor=fixture == "sd-factor")
    if fixture in ("sd-duo", "sd-slice", "sd-gated", "sd-order", "sd-gated-look"):
        return q8_sd_duo.verify(relevant, sliced=fixture == "sd-slice", gated=fixture == "sd-gated",
                                order=fixture == "sd-order", active=fixture == "sd-gated-look")
    if fixture in ("sd-live", "sd-resident", "sd-cache"):
        return q8_sd_log.verify(relevant, paired=fixture[3:])
    if fixture in ("stream", "pace"):
        return q8_sd_stream.verify(relevant, pace=fixture == "pace")
    if fixture in ("pi-projection", "pi-scatter"):
        return q8_projection_log.verify(relevant, scatter=fixture == "pi-scatter")
    if fixture in ("head-sd", "head-banks"):
        return q8_mixed_log.verify(relevant, banks=fixture == "head-banks")
    if fixture in ("pi-window", "pi-vi"):
        return q8_window_log.verify(relevant, video=fixture == "pi-vi")
    if fixture in ("pi-origin", "pi-far"):
        return q8_window_log.verify(relevant, video=True, origin_test=True)
    if fixture == "pi-feedback":
        return q8_window_log.verify(relevant, feedback=True)
    if fixture == "pi-priced":
        return q8_window_log.verify(relevant, priced=True)
    retry = fixture in ("packet-retry", "packet-layout")
    path = fixture == "packet-path"
    fixed = fixture == "packet-fixed"
    full = retry or path or fixed or fixture in ("full-head", "full-resident", "full-packet")
    resident = retry or path or fixed or fixture in ("period-resident", "full-resident", "full-packet")
    tiled = full or resident or fixture in ("period-tile", "period-tile-clear", "period-tile-lean")
    if tiled or fixture in ("pipe", "tuned", "dense", "checkpoint", "checkpoint-text", "period"):
        return q8_pipe_log.verify(relevant, tuned=fixture != "pipe", dense=fixture == "dense",
                                  checkpoint=fixture in ("checkpoint", "checkpoint-text"),
                                  period=fixture == "period", pipeline=tiled, lean=fixture == "period-tile-lean",
                                  full=full, resident=resident, packet=fixture == "full-packet",
                                  retry=retry, path=path, fixed=fixed)
    if fixture in ("sd", "cadence", "consumer", "volume", "join", "extent", "window", "sd-rsp", "sd-look"):
        return q8_sd_log.verify(relevant, cadence=fixture == "cadence", consumer=fixture == "consumer",
                                volume=fixture == "volume", join=fixture == "join", extent=fixture == "extent",
                                window=fixture == "window", rsp=fixture == "sd-rsp", look=fixture == "sd-look")
    if fixture == "idle":
        if relevant != ["STATUS,heldout_x5_v6,passed", TERMINALS["idle"]]:
            raise ValueError("unexpected idle record")
        return {"idle": True}
    if fixture == "select":
        return selection(relevant)
    if any(not line.startswith("Q8,") for line in relevant):
        raise ValueError("mixed guest records")
    result = verify_q8_band.verify(relevant, diagnose_splits=diagnose_splits)
    if fixture == "pack":
        if "runtime_pack" not in result:
            raise ValueError("expected the runtime packing control")
        return result
    if "bands" not in result:
        raise ValueError("expected the four-arm reducer")
    if (("padded_passes" in result) != (fixture in ("padded", "break")) or
            bool(result.get("break_control")) != (fixture == "break")):
        raise ValueError("padded reducer identity mismatch")
    if result.get("stage_timing") == "rejected":
        return result  # No paired timing price for a non-closing split.
    for band in result["bands"].values():
        m = band["mean_count"]
        band["paired_mean_count"] = sum(m[k] for k in ("sp_in", "run_wait", "sp_out", "reduce"))
    if result.get("break_control"):
        result["intr_delta_count"] = {}
        for arm in ("live_pos_fp16", "live_fp32"):
            off, on = (result["bands"][f"{arm}_intr{flag}"]["mean_count"] for flag in (0, 1))
            result["intr_delta_count"][arm] = {k: on[k]-off[k] for k in on}
    return result
