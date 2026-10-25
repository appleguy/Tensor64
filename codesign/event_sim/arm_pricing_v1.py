"""Opt-in, geometry-first N64 candidate pricing. No frozen Tick path is changed.

The resource DAG supplies a *known-work lower bound*, not a calibrated whole
token latency. UNKNOWN events retain symbolic durations, never zero-duration
Task objects. Provenance on inputs is not the provenance of derived estimates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import ceil
from typing import Any

from .capacity import ROM_CAP, STRICT, STRETCH
from .engram_capacity import DEFAULT_ROWS, SD_CAP, layout as engram_layout
from .resource_dag import Task, schedule_tasks

# Source ledger: see documentation in RESULT.md. Source classification belongs
# to the *constant*; applying it to a new student shape is ANALYTIC/SIM-TICK.
GEMV_BODY_MMAC_S = 120.662  # MEASURED-PHYS, docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md
GEMV_HEAD_MMAC_S = 121.866  # MEASURED-PHYS, docs/research_notes/2026-10-20_vocab_cost_n64_v1.md
PI_CTRL_BYTES_S = 14_760_000  # MEASURED-PHYS long-transfer, head16k_tick_and_hardware_handoff.md
PI_FAST_BYTES_S = 19_460_000  # MEASURED-PHYS fast-PI soak, docs/research_notes/2026-10-24_fast_pi_soak_v1.md
TICKS_PER_MS = 46_875  # N64 COP0 tick time, codesign/event_sim/trace.py
RDRAM_TOTAL = 8 * 1024 * 1024  # Expansion Pak N64 total, AGENTS.md
CONTEXT = 256  # Q16 compact-trunk manifest
FALCON_CPU_CYCLES_PER_STATE_UPDATE = 75  # HOST/EMULATOR-derived Falcon CPU profile, HANDOFF_FALCON_RSP_SCAN_2026-10-03.md
CPU_HZ_FALCON_REFERENCE = 93_750_000  # CPU nominal, same Falcon handoff

PHYSICAL_SOURCES = {
    "GEMV_BODY_MMAC_S": "MEASURED-PHYS; docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md; SOL5 INT4 body 120.662 MMAC/s",
    "GEMV_HEAD_MMAC_S": "MEASURED-PHYS; docs/research_notes/2026-10-20_vocab_cost_n64_v1.md; SOL5 121.866 MMAC/s head",
    "PI_CTRL_BYTES_S": "MEASURED-PHYS; docs/research_notes/2026-10-14_trained_G3_PI_PWD5_physical_v1.md; sustained long transfer 14.76 MB/s, not row DMA",
    "PI_FAST_BYTES_S": "MEASURED-PHYS; docs/research_notes/2026-10-24_fast_pi_soak_v1.md; fast 19.46 MB/s is not production qualified",
    "FALCON_CPU_CYCLES_PER_STATE_UPDATE": "EMULATOR/PROFILE; docs/HANDOFF_FALCON_RSP_SCAN_2026-10-03.md; different Falcon CPU implementation, sensitivity reference ONLY",
    "SCALE_FORMAT": "SOURCE; codesign/event_sim/vocab_whatif.py:int4_bytes; N/2 + N/256",
    "EMBED_ROW": "SOURCE; head16k_tick_and_hardware_handoff.md; 272 B for d512 row, unmeasured PI request",
    "SSM_PARAMS": "ANALYTIC/SOURCE; docs/research_notes/2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md; 859800 example",
    "KV_GEOMETRY": "ANALYTIC/SOURCE; docs/research_notes/2026-10-24_q16_compact_trunk_manifest_v1.md; 2 KV heads x 64 x K/V x ctx",
    "ENGRAM_LAYOUT": "SOURCE; codesign/event_sim/engram_capacity.py; slot128 measured layout; packed15 analytic only",
    "LIMITS": "PROJECT POLICY; codesign/event_sim/capacity.py; strict/stretch RAM and 64 MiB minus 128 KiB ROM",
}

@dataclass(frozen=True)
class ArmSpec:
    name: str
    layers: int = 5
    hidden: int = 512
    ffn: int = 1536
    vocab: int = 16384
    head: str = "dense_tied"  # dense_tied, factor128_tied, factor128_separate
    rank: int = 128
    context: int = CONTEXT
    kv_heads: int = 2
    kv_head_dim: int = 64
    pi: str = "ctrl"  # fast or ctrl, long-transfer for streamed matrices ONLY
    ssm_layers: tuple[int, ...] = ()  # zero-based physical layer positions
    ssm_inner: int = 512
    ssm_state_size: int = 64
    ssm_head_dim: int = 64
    ssm_groups: int = 1
    conv_width: int = 4
    moe_experts: int = 0
    moe_top_k: int = 1
    moe_shared_ffn: int = 704
    moe_expert_ffn: int = 640
    engram_rows: tuple[int, ...] = ()  # per-order rows/head; (98317,163841) is known real-v2
    engram_layout: str = "slot128"
    staging_slots: int = 2


def _positive(x: int, field: str) -> None:
    if type(x) is not int or x <= 0:
        raise ValueError(f"{field} must be a positive integer")


def validate(s: ArmSpec) -> None:
    for k in ("layers", "hidden", "ffn", "vocab", "rank", "context",
              "kv_heads", "kv_head_dim", "ssm_inner", "ssm_state_size",
              "ssm_head_dim", "ssm_groups", "conv_width", "staging_slots",
              "moe_top_k", "moe_shared_ffn", "moe_expert_ffn"):
        _positive(getattr(s, k), k)
    if not s.name.strip() or s.head not in ("dense_tied", "factor128_tied", "factor128_separate"):
        raise ValueError("invalid name or head")
    if s.pi not in ("ctrl", "fast") or s.vocab % 64:
        raise ValueError("unsupported PI or vocabulary (64-row tile required)")
    if s.head != "dense_tied" and (s.rank != 128 or s.hidden != 512):
        raise ValueError("factor128 only supports probed rank=128, hidden=512")
    if s.head == "factor128_separate" and s.hidden != 512:
        raise ValueError("272 B input ABI requires hidden=512")
    if s.kv_heads * s.kv_head_dim > s.hidden:
        raise ValueError("KV dimension exceeds hidden")
    if (len(set(s.ssm_layers)) != len(s.ssm_layers) or
            any(type(i) is not int or i < 0 or i >= s.layers for i in s.ssm_layers)):
        raise ValueError("SSM layer indices must be distinct and in-range")
    if s.ssm_inner % s.ssm_head_dim:
        raise ValueError("SSM inner must divide head dim")
    if type(s.moe_experts) is not int or s.moe_experts < 0:
        raise ValueError("invalid expert count")
    if ((s.moe_experts == 0 and s.moe_top_k != 1) or
            (s.moe_experts and s.moe_top_k > s.moe_experts)):
        raise ValueError("invalid top_k for expert count")
    if len(s.engram_rows) not in (0, 2) or any(type(x) is not int or x <= 0 for x in s.engram_rows):
        raise ValueError("Engram requires 2 positive row counts or none")
    if s.engram_layout not in ("slot128", "packed15"):
        raise ValueError("invalid Engram layout")


def int4_bytes(params: int) -> int:
    _positive(params, "params")
    if params % 256:
        raise ValueError("INT4 geometry needs 256-value scale groups")
    return params // 2 + params // 256


def _ssm(s: ArmSpec) -> dict[str, int]:
    # From the explicit Mamba2 sequential mixer in the Q16 draft. Conv + bias,
    # norm, and dt terms are not INT4 GEMV, even if stored as quantised weights.
    in_proj = s.hidden * (2 * s.ssm_inner + 2 * s.ssm_groups * s.ssm_state_size +
                          s.ssm_inner // s.ssm_head_dim)
    out_proj = s.ssm_inner * s.hidden
    conv = (s.conv_width + 1) * (s.ssm_inner + 2 * s.ssm_groups * s.ssm_state_size)
    other = s.ssm_inner + 3 * (s.ssm_inner // s.ssm_head_dim)
    return {"in_proj_macs": in_proj, "out_proj_macs": out_proj,
            "gemv_macs": in_proj + out_proj,
            "params": in_proj + out_proj + conv + other,
            "conv_macs": s.conv_width * (s.ssm_inner + 2 * s.ssm_groups * s.ssm_state_size),
            "state_updates": s.ssm_inner * s.ssm_state_size}


def _event(events: list[dict[str, Any]], kind: str, deps: tuple[str, ...],
           resource: str, *, ms: float | None, evidence: str, why: str,
           bytes_dma: int | None = None) -> str:
    identifier = f"e{len(events):03d}:{kind}"
    events.append({"event_id": identifier, "kind": kind, "deps": list(deps),
                   "resource": resource, "duration_ms": round(ms, 6) if ms is not None else None,
                   "evidence": evidence, "source_or_limit": why,
                   "bytes_dma": bytes_dma, "unknown_range_ms": [0, None] if ms is None else None})
    return identifier


def _range_status(lower: float) -> dict[str, Any]:
    # Range is [known-work lower-bound, infinity), not a statistical CI.
    return {"range_ms": [round(lower, 3), None],
            "within_667_1000": "EXCEEDS_ASSUMED_BUDGET" if lower > 1000 else "UNKNOWN",
            "at_least_1_tok_s": "EXCEEDS_ASSUMED_BUDGET" if lower > 1000 else "UNKNOWN",
            "at_least_1_5_tok_s": "EXCEEDS_ASSUMED_BUDGET" if lower > 1000 / 1.5 else "UNKNOWN",
            "flips_with_unknowns": lower <= 1000}


def price_arm(s: ArmSpec) -> dict[str, Any]:
    """Price a new arm without running any GPU or importing physical captures.

    Whole-token ms and peak RDRAM are UNKNOWN until the missing CPU, scan,
    PI short-read, packing, and linker measurements exist. The lower bounds
    are useful *prune-only*, never sufficient for a PASS.
    """
    validate(s)
    ev: list[dict[str, Any]] = []
    ssm = _ssm(s)
    embed_bytes = int4_bytes(s.vocab * s.hidden)
    rank_bytes = int4_bytes(s.rank * s.hidden) + int4_bytes(s.vocab * s.rank)
    resident_head = embed_bytes if s.head == "dense_tied" else rank_bytes
    if s.head == "factor128_separate":
        # Separate 272-byte row format lives only in cartridge SDRAM.
        input_rom = 272 * s.vocab
    elif s.head == "dense_tied":
        input_rom = 0  # same tied resident tensor as output
    else:
        input_rom = 0  # B[token] gather then A-transpose, not implemented
    head_rom = resident_head + input_rom

    prev = ()
    if s.head == "factor128_separate":
        inp = _event(ev, "EMBED_PI_ROW_READ", prev, "PI+cart", ms=None,
                     evidence="UNKNOWN", why="272-B short DMA setup/alignment/contention not measured",
                     bytes_dma=272)
        prev = (_event(ev, "EMBED_CPU_DECODE", (inp,), "CPU", ms=None,
                       evidence="UNKNOWN", why="new BE Q15 row decode and cache path unmeasured"),)
    elif s.head == "factor128_tied":
        gather = _event(ev, "EMBED_B_ROW_GATHER", prev, "CPU+RDRAM",
                        ms=None, evidence="UNKNOWN", why="B row is group-tiled, not contiguous")
        prev = (_event(ev, "EMBED_RSP_A_TRANSPOSE", (gather,), "RSP", ms=None,
                       evidence="UNKNOWN", why="A transpose/orientation kernel not built"),)
    else:
        prev = (_event(ev, "EMBED_TIED_LOOKUP", prev, "CPU+RDRAM", ms=None,
                       evidence="UNKNOWN", why="lookup/cache cost not isolated for this geometry"),)

    attention_params = s.hidden * s.hidden * 2 + 2 * s.hidden * s.kv_heads * s.kv_head_dim
    ffn_params = 3 * s.hidden * s.ffn
    if s.moe_experts:
        stored_ffn_params = 3 * s.hidden * (s.moe_shared_ffn + s.moe_experts * s.moe_expert_ffn)
        active_ffn_params = 3 * s.hidden * (s.moe_shared_ffn + s.moe_top_k * s.moe_expert_ffn)
    else:
        stored_ffn_params = active_ffn_params = ffn_params
    all_rom_weights = 0
    streamed_bytes: list[int] = []
    task_list: list[Task] = []
    engram_event = None
    if s.engram_rows:
        engram_event = _event(ev, "ENGRAM_SD_READ", prev, "SD+cart", ms=None,
                              evidence="UNKNOWN",
                              why="8x512B sectors arbitrate with PI; new layout timing unmeasured",
                              bytes_dma=4096)
    rate = PI_CTRL_BYTES_S if s.pi == "ctrl" else PI_FAST_BYTES_S
    prev_pi = None
    prev_rsp = None
    prev_load_event = None
    prev_layer_event = prev
    finished_layer_events = []
    for i in range(s.layers):
        is_ssm = i in s.ssm_layers
        mixer_params = ssm["params"] if is_ssm else attention_params
        mixer_macs = ssm["gemv_macs"] if is_ssm else attention_params
        streamed = int4_bytes(mixer_params - mixer_params % 256) + int4_bytes(active_ffn_params)
        stored = int4_bytes(mixer_params - mixer_params % 256) + int4_bytes(stored_ffn_params)
        # Residual SSM scalar metadata rounded down here is explicitly unpriced;
        # bytes above are *minimum payload* for known 256-element groups.
        all_rom_weights += stored
        streamed_bytes.append(streamed)
        pi_name, rsp_name = f"layer{i}_pi", f"layer{i}_rsp"
        deps = () if prev_pi is None else (prev_pi,)
        if i >= s.staging_slots:
            deps += (f"layer{i-s.staging_slots}_rsp_done",) if s.moe_experts else (
                f"layer{i-s.staging_slots}_rsp",)
        if s.moe_experts:
            # A selected expert is unknown until *after* the shared FFN and
            # CPU router. Do not optimistically preload expert weights.
            shared_macs = mixer_macs + 3 * s.hidden * s.moe_shared_ffn
            shared_bytes = (int4_bytes(mixer_params-mixer_params%256)
                            + int4_bytes(3*s.hidden*s.moe_shared_ffn))
            expert_macs = 3*s.hidden*s.moe_top_k*s.moe_expert_ffn
            expert_bytes = int4_bytes(expert_macs)
        else:
            shared_macs = mixer_macs + active_ffn_params
            shared_bytes = streamed
        task_list.append(Task(pi_name, ceil(shared_bytes/rate*1000*TICKS_PER_MS),
                              ("PI", "cart"), deps))
        task_list.append(Task(rsp_name,
                              ceil(shared_macs/(GEMV_BODY_MMAC_S*1e6)*1000*TICKS_PER_MS),
                              ("RSP",), (pi_name,) if prev_rsp is None else (pi_name, prev_rsp)))
        if s.moe_experts:
            expert_pi_name = f"layer{i}_expert_pi"
            done_name = f"layer{i}_rsp_done"
            task_list.append(Task(expert_pi_name,
                                  ceil(expert_bytes/rate*1000*TICKS_PER_MS),
                                  ("PI", "cart"), (rsp_name,)))
            task_list.append(Task(done_name,
                                  ceil(expert_macs/(GEMV_BODY_MMAC_S*1e6)*1000*TICKS_PER_MS),
                                  ("RSP",), (expert_pi_name, rsp_name)))
            prev_pi, prev_rsp = expert_pi_name, done_name
        else:
            prev_pi, prev_rsp = pi_name, rsp_name
        load_deps = (prev_load_event,) if prev_load_event else prev_layer_event
        if i >= s.staging_slots:
            load_deps += finished_layer_events[i-s.staging_slots]
        pi_ev = _event(ev, "WEIGHT_PI_STREAM", load_deps, "PI+cart",
                       ms=shared_bytes / rate * 1000, evidence="ANALYTIC",
                       why="known common INT4+scale geometry / long-transfer PI rate",
                       bytes_dma=shared_bytes)
        mixer_deps = (pi_ev,) + prev_layer_event
        if is_ssm:
            # The output GEMV cannot precede scan/state IO. No UNKNOWN stage
            # is silently represented as a zero-time scheduled task.
            in_ev = _event(ev, "SSM_IN_PROJ", mixer_deps, "RSP",
                           ms=ssm["in_proj_macs"] / GEMV_BODY_MMAC_S / 1000,
                           evidence="ANALYTIC", why="input projection MACs / SOL5 body GEMV rate")
            conv_ev = _event(ev, "SSM_CONV", (in_ev,), "RSP?", ms=None,
                             evidence="UNKNOWN",
                             why=f"{ssm['conv_macs']} elementwise convolution MACs; GEMV rate inapplicable")
            scan_ev = _event(ev, "SSM_SELECTIVE_SCAN_STATE_RW", (conv_ev,),
                             "RSP+RDRAM", ms=None, evidence="UNKNOWN",
                             why=f"{ssm['state_updates']} recurrence updates, state read/write/cache unmeasured")
            mixer_done = _event(ev, "SSM_OUT_PROJ", (scan_ev,), "RSP",
                                ms=ssm["out_proj_macs"] / GEMV_BODY_MMAC_S / 1000,
                                evidence="ANALYTIC", why="output projection MACs / SOL5 body GEMV rate")
        else:
            mixer_done = _event(ev, "ATTENTION_GEMV", mixer_deps, "RSP",
                                ms=mixer_macs / GEMV_BODY_MMAC_S / 1000,
                                evidence="ANALYTIC",
                                why="attention projection MACs / SOL5 body GEMV rate; non-GEMV attention UNKNOWN")
        if s.moe_experts:
            shared_ev = _event(ev, "FFN_SHARED_GEMV", (mixer_done,), "RSP",
                               ms=3*s.hidden*s.moe_shared_ffn/GEMV_BODY_MMAC_S/1000,
                               evidence="ANALYTIC", why="shared FFN INT4 GEMV MACs")
            router_ev = _event(ev, "MOE_ROUTER_AND_DISPATCH", (shared_ev,),
                               "CPU+RDRAM", ms=None, evidence="UNKNOWN",
                               why="routing after shared FFN; top-k scheduling uncalibrated")
            expert_pi_ev = _event(ev, "MOE_EXPERT_PI_STREAM", (router_ev,),
                                  "PI+cart", ms=expert_bytes/rate*1000,
                                  evidence="ANALYTIC",
                                  why="expert selection precedes PI; long-transfer bandwidth only",
                                  bytes_dma=expert_bytes)
            ffn_ev = _event(ev, "FFN_EXPERT_GEMV", (expert_pi_ev,), "RSP",
                            ms=expert_macs/GEMV_BODY_MMAC_S/1000,
                            evidence="ANALYTIC", why="selected expert INT4 GEMV work; staging UNKNOWN")
        else:
            ffn_ev = _event(ev, "FFN_ACTIVE_GEMV", (mixer_done,), "RSP",
                           ms=active_ffn_params / GEMV_BODY_MMAC_S / 1000,
                           evidence="ANALYTIC", why="active FFN INT4 GEMV MACs")
        tail_events = [ffn_ev]
        prev_layer_event = tuple(tail_events)
        finished_layer_events.append(prev_layer_event)
        prev_load_event = expert_pi_ev if s.moe_experts else pi_ev
        prev = prev_layer_event

    # No unknown event ever becomes a zero-time Tick Task. Known-work DAG
    # explicitly drops the missing CPU/scan/row-read edges: it is a floor.
    head_a_macs = s.rank * s.hidden if s.head != "dense_tied" else 0
    head_b_macs = s.vocab * (s.rank if s.head != "dense_tied" else s.hidden)
    if engram_event is not None:
        prev += (engram_event,)
    head_a = None
    if head_a_macs:
        head_a = _event(ev, "HEAD_A", prev, "RSP",
                        ms=head_a_macs / GEMV_HEAD_MMAC_S / 1000,
                        evidence="ANALYTIC", why="head GEMV shape scaling only, physical probe ratio")
        quant = _event(ev, "CPU_QUANT", (head_a,), "CPU", ms=None,
                       evidence="UNKNOWN", why="dynamic q6 -> float -> QAT requant, 0.141 ms fixed-shift probe NOT transferable")
        prev = (quant,)
    head_b = _event(ev, "HEAD_B", prev, "RSP",
                    ms=head_b_macs / GEMV_HEAD_MMAC_S / 1000,
                    evidence="ANALYTIC", why="RSP head GEMV geometry / physical SOL5 head rate")
    out = _event(ev, "HEAD_OUTPUT_CPU", (head_b,), "CPU+cache", ms=None,
                 evidence="UNKNOWN", why="real decoder output unpack, cache, sampling path unmeasured for candidate")
    _event(ev, "TOKEN_END", (out,), "CPU", ms=None,
           evidence="UNKNOWN", why="stage sync and scheduler gaps unknown")
    task_list.append(Task("head_rsp_floor", ceil((head_a_macs+head_b_macs) /
                          (GEMV_HEAD_MMAC_S * 1e6) * 1000 * TICKS_PER_MS),
                          ("RSP",), (prev_rsp,)))
    sched = schedule_tasks(task_list, {"PI": 1, "cart": 1, "RSP": 1})
    known_floor_ms = sched.makespan_ticks / TICKS_PER_MS
    # This is a what-if sensitivity anchor, NOT a lower/upper bound or RSP timing.
    cpu_reference_ms = (len(s.ssm_layers) * ssm["state_updates"] *
                        FALCON_CPU_CYCLES_PER_STATE_UPDATE / CPU_HZ_FALCON_REFERENCE * 1000)
    kv_bytes = (s.layers-len(s.ssm_layers)) * s.context * 2 * s.kv_heads * s.kv_head_dim
    state_bytes = len(s.ssm_layers) * ssm["state_updates"] * 2  # illustrative INT16 state
    # At most L weights can be simultaneously staged in an L-layer token.
    # The user may request more slots than layers as a scheduling what-if,
    # but those extra slots never become allocations or cause a false RAM FAIL.
    allocated_staging_slots = min(s.staging_slots, s.layers)
    staging = allocated_staging_slots * max(streamed_bytes)
    # This does NOT claim to account for scratch, code, stack, metadata or alignment.
    accounted = resident_head + kv_bytes + state_bytes + staging + 4*s.vocab + (272 if input_rom else 0)
    eram = None
    if s.engram_rows:
        eram = engram_layout({
            "engram_orders": (2, 3), "engram_rows": s.engram_rows,
            "engram_heads": 4, "engram_dhead": 64, "engram_bits": 4,
            "engram_reads": 8, "engram_layout": s.engram_layout,
        })
    return {
        "schema": "tick-arm-pricing.v1", "spec": asdict(s),
        "ms_token": {"value": None, "evidence": "UNKNOWN",
                     "reason": "not a full-token simulator: CPU/scan/small PI/arbitration uncalibrated",
                     **_range_status(known_floor_ms)},
        "known_work_tick_floor": {"value_ms": round(known_floor_ms, 3),
                                   "evidence": "SIM-TICK",
                                   "conditional_budget_headroom_ms": {
                                       "667ms": round(1000 / 1.5 - known_floor_ms, 3),
                                       "1000ms": round(1000 - known_floor_ms, 3),
                                   },
                                   "headroom_qualifier": "conditional additional serial work only; not a validated whole-token slack or guaranteed bound",
                                   "method": f"resource_dag: {s.staging_slots}-slot opt-in streamed-weight PI/RSP overlap; no CPU/SD/row-read unknown costs",
                                   "validation": "UNVALIDATED for Q16 trunk"},
        "rdram_peak": {"value": None, "evidence": "UNKNOWN",
                       "range_bytes": [accounted, None],
                       "accounted_analytic_bytes": accounted,
                       "staging_slots_requested": s.staging_slots,
                       "staging_slots_allocated": allocated_staging_slots,
                       "staging_bytes_accounted": staging,
                       "strict_analytic_headroom_bytes": STRICT - accounted,
                       "stretch_analytic_headroom_bytes": STRETCH - accounted,
                       "strict_status": "IMPOSSIBLE_WITH_ASSUMED_STAGING" if accounted > STRICT else "UNKNOWN",
                       "stretch_status": "IMPOSSIBLE_WITH_ASSUMED_STAGING" if accounted > STRETCH else "UNKNOWN",
                       "missing": "code/stack/scratch/temporary GEMV buffers/fragmentation and actual linker high-water"},
        "cartridge_bytes": {"value": None, "evidence": "UNKNOWN",
                            "minimum_analytic_bytes": all_rom_weights + head_rom,
                            "range_bytes": [all_rom_weights + head_rom, None],
                            "rom_floor_fits": all_rom_weights + head_rom <= ROM_CAP,
                            "missing": "header/alignment/padding/non-INT4 scalar parameters; debug-window packing"},
        "engram_sd": None if eram is None else {
            "evidence": "ANALYTIC", "required_bytes": eram["SD_required_bytes"],
            "within_512mib": eram["SD_required_bytes"] <= SD_CAP,
            "layout": s.engram_layout, "reads_per_token": eram["SD_reads_per_token"],
            "bytes_per_token": eram["SD_bytes_read_per_token"]},
        "unknown_sensitivity": {
            "ssm_cpu_falcon_reference_ms": round(cpu_reference_ms, 3),
            "ssm_state_updates_per_token": len(s.ssm_layers) * ssm["state_updates"],
            "ssm_int16_state_read_write_payload_bytes": len(s.ssm_layers) * ssm["state_updates"] * 4,
            "ssm_conv_macs_per_token": len(s.ssm_layers) * ssm["conv_macs"],
            "evidence": "ANALYTIC geometry and CPU-Falcon sensitivity; not physical RSP scan",
            "ssm_recurrence_plus_state_io_ms": {"evidence": "UNKNOWN", "range_ms": [0, None],
                    "scenario_cpu_falcon_ms": round(cpu_reference_ms, 3)},
            "ssm_conv_ms": {"evidence": "UNKNOWN", "range_ms": [0, None]},
            "input_short_pi_and_decode_ms": {"evidence": "UNKNOWN", "range_ms": [0, None]},
            "moe_router_ms": {"evidence": "UNKNOWN", "range_ms": [0, None]},
            "full_token_cpu_and_arbitration_ms": {"evidence": "UNKNOWN", "range_ms": [0, None]},
            "note": "0 denotes only a mathematical lower bound, NEVER a measured 0-ms event or finite upper bound"},
        "event_plan": ev,
        "provenance": {"physical_constants": PHYSICAL_SOURCES,
                       "output_classes": ["SIM-TICK", "ANALYTIC", "UNKNOWN"],
                       "not": ["MEASURED-PHYS whole-token", "physical RAM fit", "trained model quality"]},
    }


def q16_arms(pi: str = "ctrl") -> list[ArmSpec]:
    """Pre-freeze candidate catalog; proxies are explicitly named."""
    base = ArmSpec("A0_frozen_8K", vocab=8192, pi=pi)
    a2 = replace(base, name="A2_dense_tied_16K", vocab=16384)
    a3 = replace(a2, name="A3_tied_r128", head="factor128_tied")
    a9 = replace(a2, name="A9_separate_r128", head="factor128_separate")
    return [base, a2, a3, a9,
            replace(a2, name="H3_Mamba2_SASAS", ssm_layers=(0, 2, 4)),
            replace(a2, name="H1_Mamba2_SSASS", ssm_layers=(0, 1, 3, 4)),
            replace(a2, name="H5_Mamba2_SSSSS", ssm_layers=(0, 1, 2, 3, 4)),
            replace(a2, name="MoE10_top1_Engram", moe_experts=10, moe_top_k=1,
                    engram_rows=DEFAULT_ROWS),
            replace(a2, name="MoE10_top2_Engram", moe_experts=10, moe_top_k=2,
                    engram_rows=DEFAULT_ROWS)]



def vocab_head_arms(pi: str = "ctrl") -> list[ArmSpec]:
    """Full 8K/12K/16K by dense/tied-128/separate-128 head grid.

    These are hardware what-ifs, NOT extra pre-registered Q16 training arms.
    """
    return [ArmSpec(name=f"V{v}_{head}", vocab=v, head=head, pi=pi)
            for v in (8192, 12288, 16384)
            for head in ("dense_tied", "factor128_tied", "factor128_separate")]


def vocab_head_table_markdown(pi: str = "ctrl") -> str:
    rows = ["| Vocab | Head/input | SIM-TICK work subtotal ms/tok | RDRAM accounted MiB | Cartridge payload minimum MiB | Whole-token timing |",
            "|---:|---|---:|---:|---:|---|"]
    for spec in vocab_head_arms(pi):
        result = price_arm(spec)
        rows.append(
            f"| {spec.vocab} | {spec.head} | "
            f"{result['known_work_tick_floor']['value_ms']:.1f} | "
            f"{result['rdram_peak']['accounted_analytic_bytes']/2**20:.2f} | "
            f"{result['cartridge_bytes']['minimum_analytic_bytes']/2**20:.2f} | UNKNOWN |")
    return "\n".join(rows)

def resource_margin_table_markdown(pi: str = "ctrl") -> str:
    """Sensitivity to one vs two staged layers and measured PI profiles.

    Margins are projections from a conditional resource schedule. They
    reveal which layout assumptions change the *screening* decision, not
    which arms have passed the physical N64 gate.
    """
    rows = [
        "| Arm | PI profile | Staging slots | SIM-TICK known work ms/token | Conditional 667ms margin | Conditional 1000ms margin | Accounted RDRAM MiB | Strict RAM margin KiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("ctrl", "fast"):
        for spec in q16_arms(mode):
            for slots in (1, 2):
                priced = price_arm(replace(spec, staging_slots=slots))
                tick = priced["known_work_tick_floor"]
                ram = priced["rdram_peak"]
                margins = tick["conditional_budget_headroom_ms"]
                rows.append(
                    f"| {spec.name} | {mode} | {slots} | "
                    f"{tick['value_ms']:.1f} | {margins['667ms']:.1f} | "
                    f"{margins['1000ms']:.1f} | "
                    f"{ram['accounted_analytic_bytes']/2**20:.2f} | "
                    f"{ram['strict_analytic_headroom_bytes']/1024:.1f} |"
                )
    return "\n".join(rows)


def table_markdown(pi: str = "ctrl") -> str:
    rows = ["| Arm | SIM-TICK known-work floor ms/tok | Whole-token range ms/tok | RDRAM accounted MiB / strict | ROM payload min MiB | 667-1000 ms gate |",
            "|---|---:|---|---|---:|---|"]
    for spec in q16_arms(pi):
        v = price_arm(spec)
        m = v["ms_token"]
        r = v["rdram_peak"]
        c = v["cartridge_bytes"]
        rows.append(f"| {spec.name} | {v['known_work_tick_floor']['value_ms']:.1f} | "
                    f"[{m['range_ms'][0]:.1f}, UNKNOWN] | "
                    f"{r['accounted_analytic_bytes']/2**20:.2f} / {r['strict_status']} | "
                    f"{c['minimum_analytic_bytes']/2**20:.2f} | "
                    f"{m['within_667_1000']} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table_markdown())
