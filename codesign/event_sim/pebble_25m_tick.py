"""Opt-in Tick pricing model for Pebble-25M per-token serving. No frozen path changes.

The model reproduces the measured PW6 CPU build once, then prices the build
order the plan uses:

  current_pw6   PW6 as measured: CPU matvec, synchronous pack reader, W6 pack
  a_rsp_only    (a) RSP tile GEMV v2 only, same W6 pack and synchronous reader
  b_pins_strict (b) (a) + the two pins that fit the strict RDRAM budget, and the
                    mixed 5-bit policy pack
  c_pins_pipe   (c) (b) + the prefetch ring / stage overlap (the CP-SAT B condition)

Evidence labels follow the Tick README: PHYSICAL values are measured console or
host numbers; EMULATOR values come from Ares; SIM-TICK / SIM-PIPE / ANALYTIC
values are model outputs. A label belongs to the constant or the stage, never to
the derived whole-token wall by itself.

The model is default OFF: importing it changes no calibrated decoder, trace,
frozen Sum or resource scheduler, and it never runs a console/emulator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from typing import Any

from codesign import pwd0
from .capacity import ROM_CAP, STRICT, STRETCH
from .resource_dag import Task, schedule_tasks

# Authoring provenance for the report.  The lane moved models mid-task.
MODEL = "inkling"
TAKEOVER_MODEL = "ds4"

# Clock and unit constants: SOURCE (codesign/event_sim/trace.py, CP0 tick).
TICK_HZ = 46_875_000
CPU_HZ = 93_750_000
RSP_HZ = 62_500_000
US = 1_000_000
TICKS_PER_MS = TICK_HZ / 1000.0

# Pebble-25M geometry: SOURCE (pack manifest geometry block, CP-SAT script).
D_MODEL, D_INNER, D_STATE, D_CONV, M_HEADDIM = 608, 1216, 128, 4, 64
M_HEADS = D_INNER // M_HEADDIM              # 19
CONV_CH = D_INNER + 2 * D_STATE             # 1472
IN_ROWS = 2 * D_INNER + 2 * D_STATE + M_HEADS  # 2707
A_HEADS, A_HD = 8, 76
MLP, VOCAB, CTX = 2432, 2048, 128
LAYERS = ("m", "m", "m", "a", "m", "m", "m", "a")
MAMBA_LAYERS = LAYERS.count("m")            # 6
STATE_ELEMS = M_HEADS * M_HEADDIM * D_STATE  # 155,648 per Mamba layer

# 21 quantized matrices: (name, rows, K, bits).  SOURCE:
# mac.local ~/T64-build/pebble-quality-20261201/out/pack.gptq.manifest.json,
# copied through scripts/pebble_cpsat_token_schedule.py:MATRICES.
MATRICES: tuple[tuple[str, int, int, int], ...] = (
    ("blocks.0.mixer.in_proj.weight", 2707, 608, 5),
    ("blocks.0.mixer.out_proj.weight", 608, 1216, 6),
    ("blocks.1.mixer.in_proj.weight", 2707, 608, 5),
    ("blocks.1.mixer.out_proj.weight", 608, 1216, 6),
    ("blocks.2.mixer.in_proj.weight", 2707, 608, 5),
    ("blocks.2.mixer.out_proj.weight", 608, 1216, 6),
    ("blocks.3.fc1.weight", 2432, 608, 6),
    ("blocks.3.fc2.weight", 608, 2432, 6),
    ("blocks.3.wo.weight", 608, 608, 4),
    ("blocks.3.wqkv.weight", 1824, 608, 6),
    ("blocks.4.mixer.in_proj.weight", 2707, 608, 5),
    ("blocks.4.mixer.out_proj.weight", 608, 1216, 6),
    ("blocks.5.mixer.in_proj.weight", 2707, 608, 5),
    ("blocks.5.mixer.out_proj.weight", 608, 1216, 6),
    ("blocks.6.mixer.in_proj.weight", 2707, 608, 6),
    ("blocks.6.mixer.out_proj.weight", 608, 1216, 6),
    ("blocks.7.fc1.weight", 2432, 608, 5),
    ("blocks.7.fc2.weight", 608, 2432, 6),
    ("blocks.7.wo.weight", 608, 608, 5),
    ("blocks.7.wqkv.weight", 1824, 608, 6),
    ("wte.weight", 2048, 608, 6),
)
CODE_TOTAL, SCALE_TOTAL = 17_570_320, 791_400
TIL03_PAD_TOTAL = 13_000

# Pins.  The CP-SAT B set is the only two-matrix set that fits strict RAM.
B_PINS = ("blocks.3.wqkv.weight", "wte.weight")
LEDGER_PIN = ("blocks.3.fc1.weight", "blocks.3.wo.weight",
              "blocks.4.mixer.out_proj.weight", "blocks.7.fc1.weight",
              "blocks.7.wo.weight")
LEDGER_PIN_B = 3_132_416        # ledger arithmetic, code+scale only

# Packs.  POLICY is the mixed 5-bit pack the CP-SAT schedules.  W6 is what PW6
# actually ran (all-slimmed 6-bit); its per-token stream is measured.
POLICY_PACK_B = CODE_TOTAL + SCALE_TOTAL + TIL03_PAD_TOTAL  # 18,374,720
W6_PACK_B = 20_024_832          # PHYSICAL pack_bytes (run sheet)
W6_STREAM_B = 19_785_500        # PHYSICAL pi_bytes/token (run sheet)

# ---------------------------------------------------------------------------
# Measured anchors (PHYSICAL unless stated).
PW6_WALL_MS = 8_725.549          # PHYSICAL, 2026-12-02 run sheet
PW6_WALL_RERUN_MS = 8_725.563    # PHYSICAL, 2026-12-04 re-run
PW6_PI_MS = 1_150.883            # PHYSICAL, PEBBLE_DONE
PW6_PI_BYTES = 19_785_500        # PHYSICAL, pi_bytes/token
LEDGER_S_PER_TOKEN = 0.969_924   # frozen ledger prediction (PI-wall price)
PI_W6_DEMO_Bps = PW6_PI_BYTES / (PW6_PI_MS / 1000.0)  # 17.19 MB/s decimal

# PI rate evidence: PHYSICAL.  The sheet quotes 16.39 MiB/s (= 17.19 MB/s) for
# PW6; the idle pack soak is 19.45 MB/s decimal (18.36 MB/token, 0.9436 s).
_OLD = pwd0.replaying("pwd4")
PI_IDLE_Bps = 19_467_979.068 if _OLD else pwd0.rate()
PI_CPU_Bps = 18_930_000.0 if _OLD else pwd0.rate()    # no PWD0 rate under CPU load is used yet
PI_SPDMA_Bps = 18_610_000.0 if _OLD else pwd0.rate()  # same for RSP copies

# Ares EMU profile: EMULATOR, 2026-12-01_pebble25_ares_emu_profile.md.
EMU_MS_TOKEN = 10_058.733
EMU_GEMV_MS = 8_037.39
EMU_GEMV_SHARE = 0.7978
EMU_PI_MS = 1_223.2
EMU_MAMBA_MS = 674.6
EMU_ATTN_MS = 37.2
EMU_PI_BPS = 14_320_000.0

# CP-SAT v2 headline and checks: SIM-CPSAT, 2026-12-01_pebble25_cpsat_schedule.md.
CPSAT = {
    "evidence": "SIM-CPSAT",
    "A_asis_s": 1.2859,
    "B_contract_opt_s": 0.8444,
    "B_lp_bound_s": 0.7842,
    "B_bracket_s": (0.8100, 0.8444),
    "B_high_s": 1.0839,
    "C_full_opt_s": 0.8510,
    "C_no_pins_s": 0.9440,
    "C_no_pipelining_s": 0.9078,
    "cpu_central_s": 0.476,
    "cpu_high_s": 0.909,
    "ledger_floor_s": 0.7613,
    "pi_Bps": 19_467_979.068,
    "stream_B": 18_374_720,
    "B_stream_B": 16_438_720,
    "B_pins_B": 1_936_000,
    "B_buffer_B": 1_451_008,
    "B_ram_B": 7_597_208,
}

# RSP tile GEMV v2: SIM-PIPE-UNVALIDATED (benchmarks/n64/rsp/pebble_tile_gemv_v2.S,
# T64TIL03).  Per-8-row-block cycles; the total is asserted at import.
RSP_V2 = {
    "layout": "T64TIL03",
    "row_block": 8,
    "cyc_per_block": {4: 116.875, 5: 168.875, 6: 160.875},
    "total_cyc": 8_095_872,
}
PROLOGUE_CYC = 4.0              # RSP cycles per activation value, ANALYTIC
RSPQ_MS = 0.0213               # per RSPQ command, MEASURED-PHYS upper bound
SP_DMA_Bps = 150_000_000.0     # B/s, MEASURED-PHYS loaded range
SP_DMA_CONTENTION = 1.04       # MEASURED-PHYS
GEMV_SCALE = 1.0               # central; 1.15 high, ANALYTIC
RSP_CPU_CONVERSION_MS = 3.5    # RSPQ/prologue CPU-side, ANALYTIC

# RDRAM model: SOURCE/ANALYTIC (same decomposition as CP-SAT).
RAM_BASE_FIXED = 2_342_424
STATE_B_CPU16 = STATE_ELEMS * 2   # 311,296 B per Mamba layer
STAGE_256K = 262_144

# EMU non-GEMV non-PI work: 10,058.733 - 8,037.39 - 1,223.2 = 798.1 ms.
EMU_NON_GEMV_MS = EMU_MS_TOKEN - EMU_GEMV_MS - EMU_PI_MS

# CPU GEMV share of PW6: ANALYTIC application of the EMU share to the measured
# wall.  It reproduces PW6 by construction; it is not an independent prediction.
CPU_GEMV_MS = EMU_GEMV_SHARE * PW6_WALL_MS
CPU_NON_GEMV_MS = PW6_WALL_MS - CPU_GEMV_MS - PW6_PI_MS


def code_bytes(m: tuple[str, int, int, int], bits: int | None = None) -> int:
    """Packed code bytes: rows x ceil(K/64) groups x 8 values x bits / 8."""
    _, rows, k, baked = m
    b = baked if bits is None else bits
    return rows * ceil(k / 64) * 8 * b


def scale_bytes(m: tuple[str, int, int, int]) -> int:
    """Scale bytes: 2 B per 64-column group per row (manifest layout)."""
    _, rows, k, _ = m
    return rows * 2 * ceil(k / 64)


def tile_bytes(m: tuple[str, int, int, int], bits: int | None = None) -> int:
    """T64TIL03 tile bytes: code+scale plus the short last 8-row block pad."""
    _, rows, k, baked = m
    b = baked if bits is None else bits
    base = code_bytes(m, b) + scale_bytes(m)
    short = rows % 8
    if short:
        base += ceil(k / 64) * (8 - short) * (8 * b + 2)
    return base


def gemv_cycles_v2(bits: int | None = None) -> float:
    """T64TIL03 GEMV cycles.  ``bits`` overrides every matrix (W6 pack)."""
    total = 0.0
    for m in MATRICES:
        b = m[3] if bits is None else bits
        total += ceil(m[2] / 64) * ceil(m[1] / 8) * RSP_V2["cyc_per_block"][b]
    return total


POLICY_TILES_B = sum(tile_bytes(m) for m in MATRICES)
W6_TILES_B = sum(tile_bytes(m, bits=6) for m in MATRICES)
# The W6 reader streams code+scale per matrix, not the T64TIL03 pad bytes:
# 19,785,000 B + 500 B = the measured 19,785,500 B/token.
W6_READ_B = sum(code_bytes(m, bits=6) + scale_bytes(m) for m in MATRICES)
W6_EXTRA_B = W6_STREAM_B - W6_READ_B

# Input checks: the table must reproduce the pack manifest and the v2 total.
assert sum(m[1] * m[2] for m in MATRICES) == 24_428_224
assert sum(code_bytes(m) for m in MATRICES) == CODE_TOTAL
assert sum(scale_bytes(m) for m in MATRICES) == SCALE_TOTAL
assert POLICY_TILES_B == POLICY_PACK_B, (POLICY_TILES_B, POLICY_PACK_B)
assert abs(gemv_cycles_v2() - RSP_V2["total_cyc"]) < 1.0
# The ledger's 3,132,416 B is its own arithmetic.  The same five names are
# 3,277,120 B of code+scale in the v2 pack; the 144,704 B delta is a pack
# choice, not a transcription error.
LEDGER_PIN_V2_B = sum(code_bytes(m) + scale_bytes(m)
                      for m in MATRICES if m[0] in LEDGER_PIN)
assert LEDGER_PIN_V2_B == 3_277_120, LEDGER_PIN_V2_B


@dataclass(frozen=True)
class PebblePlan:
    """One build plan.  Defaults are the measured PW6 build."""
    name: str
    pack: str = "w6"                 # w6 | policy5
    gemv: str = "cpu"                # cpu | rsp_v2
    pins: tuple[str, ...] = ()
    pipelining: bool = False         # prefetch ring + stage lead
    pi_Bps: float = PI_W6_DEMO_Bps
    stage_B: int = STAGE_256K

    def validate(self) -> None:
        if not self.name:
            raise ValueError("plan name must be nonempty")
        if self.pack not in ("w6", "policy5"):
            raise ValueError(f"unknown pack {self.pack!r}")
        if self.gemv not in ("cpu", "rsp_v2"):
            raise ValueError(f"unknown gemv {self.gemv!r}")
        names = {m[0] for m in MATRICES}
        unknown = set(self.pins) - names
        if unknown:
            raise ValueError(f"unknown pinned matrices: {sorted(unknown)}")
        if self.pi_Bps <= 0:
            raise ValueError("pi_Bps must be positive")
        if self.stage_B < 0:
            raise ValueError("stage_B must be nonnegative")
        if self.gemv == "cpu" and self.pack != "w6":
            raise ValueError("the CPU matvec plan is the W6 build")
        if self.gemv == "cpu" and self.pins:
            raise ValueError("the CPU matvec plan pins nothing")

    def pack_B(self) -> int:
        return W6_STREAM_B if self.pack == "w6" else POLICY_PACK_B

    def pinned_B(self) -> int:
        return sum(tile_bytes(m) for m in MATRICES if m[0] in self.pins)

    def stream_B(self) -> int:
        return self.pack_B() - self.pinned_B()

    def bits(self) -> int | None:
        return 6 if self.pack == "w6" else None


def ram(plan: PebblePlan) -> dict[str, Any]:
    """RDRAM accounting for one plan.  ANALYTIC; not a linker high-water."""
    plan.validate()
    state = MAMBA_LAYERS * STATE_B_CPU16
    total = RAM_BASE_FIXED + state + plan.pinned_B() + plan.stage_B
    return {
        "evidence": "ANALYTIC",
        "base_fixed_B": RAM_BASE_FIXED,
        "state_B": state,
        "pinned_B": plan.pinned_B(),
        "stage_B": plan.stage_B,
        "total_B": total,
        "strict_B": STRICT,
        "strict_slack_B": STRICT - total,
        "stretch_B": STRETCH,
        "stretch_slack_B": STRETCH - total,
        "strict_status": "FITS" if total <= STRICT else "OVER",
        "missing": "code/stack/scratch/temporary GEMV buffers/alignment",
    }


def matrix_rsp_ms(m: tuple[str, int, int, int], bits: int | None = None) -> tuple[float, float]:
    """(compute_ms, sp_dma_ms) for one matrix.  SIM-PIPE + MEASURED-PHYS DMA."""
    _, rows, k, baked = m
    b = baked if bits is None else bits
    cycles = (ceil(k / 64) * ceil(rows / 8) * RSP_V2["cyc_per_block"][b] * GEMV_SCALE
              + k * PROLOGUE_CYC)
    comp_ms = cycles / RSP_HZ * 1000.0 + RSPQ_MS
    dma_bytes = tile_bytes(m, b) + rows * 4 + k * 2
    dma_ms = dma_bytes / SP_DMA_Bps * 1000.0 * SP_DMA_CONTENTION
    return comp_ms, dma_ms


def rsp_window_ms(plan: PebblePlan) -> float:
    """GEMV window: per-matrix max(compute, double-buffered SP DMA) sum."""
    return sum(max(*matrix_rsp_ms(m, plan.bits())) for m in MATRICES)


def _ticks(ms: float) -> int:
    return max(0, int(round(ms * TICKS_PER_MS)))


def _rsp_tasks(plan: PebblePlan, pi_ms: float, cpu_ms: float,
               tokens: int = 1) -> list[Task]:
    """Per-matrix PI -> GEMV chain.  Sync: next chunk waits the consume.

    The GEMV window is max(compute, SP DMA) because the tile kernel double
    buffers RDRAM -> DMEM (CP-SAT costs() models the same window).  ``tokens``
    unrolls the chain so a pipelined plan can report its steady-state period,
    not its one-token fill + drain (CP-SAT unrolls NT = 3 for the same reason).
    """
    tasks: list[Task] = []
    prev_pi: str | None = None
    prev_gemv: str | None = None
    bits = plan.bits()

    for t in range(tokens):
        # The W6 measured stream is 500 B/token beyond the 21 code+scale slabs.
        extra = W6_EXTRA_B if plan.pack == "w6" else 0
        if extra:
            extra_ms = extra / plan.pi_Bps * 1000.0
            extra_name = f"pi{t}_extra"
            tasks.append(Task(extra_name, _ticks(extra_ms), ("pi",),
                              (prev_pi,) if prev_pi else ()))
            prev_pi = extra_name

        for i, m in enumerate(MATRICES):
            name = m[0]
            pinned = name in plan.pins
            chunk_B = (code_bytes(m, bits) + scale_bytes(m)
                       if plan.pack == "w6" else tile_bytes(m, bits))
            pi_i_ms = 0.0 if pinned else chunk_B / plan.pi_Bps * 1000.0
            pi_deps: tuple[str, ...] = ()
            if prev_pi is not None:
                pi_deps = (prev_pi,)
            if not plan.pipelining and prev_gemv is not None:
                pi_deps = (prev_gemv,)   # synchronous reader: issue after consume
            pi_name = f"pi{t}_{i}"
            tasks.append(Task(pi_name, _ticks(pi_i_ms), ("pi",), pi_deps))

            comp_ms, dma_ms = matrix_rsp_ms(m, bits)
            gemv_deps = (pi_name,) + ((prev_gemv,) if prev_gemv else ())
            gemv_name = f"gemv{t}_{i}"
            tasks.append(Task(gemv_name, _ticks(max(comp_ms, dma_ms)),
                              ("rsp",), gemv_deps))
            prev_pi, prev_gemv = pi_name, gemv_name

        cpu_dep = ((prev_gemv,) if not plan.pipelining and prev_gemv
                   else (f"gemv{t}_0",))
        tasks.append(Task(f"cpu{t}", _ticks(cpu_ms), ("cpu",), cpu_dep))
    return tasks


def _cpu_tasks() -> list[Task]:
    return [
        Task("pi_stream", _ticks(PW6_PI_MS), ("pi",), ()),
        Task("cpu_matvec", _ticks(CPU_GEMV_MS), ("cpu",), ("pi_stream",)),
        Task("cpu_non_gemv", _ticks(CPU_NON_GEMV_MS), ("cpu",), ("cpu_matvec",)),
    ]


def price(plan: PebblePlan) -> dict[str, Any]:
    """Price one plan.  Whole-token output is SIM-TICK; inputs keep their labels."""
    plan.validate()
    pi_ms = plan.stream_B() / plan.pi_Bps * 1000.0
    cpu_ms = CPU_NON_GEMV_MS + (0.0 if plan.gemv == "cpu" else RSP_CPU_CONVERSION_MS)
    first_token_ms = None
    if plan.gemv == "cpu":
        tasks = _cpu_tasks()
        capacities = {"pi": 1, "cpu": 1}
        comp_ms = CPU_GEMV_MS
        pi_window_ms = pi_ms
        sched = schedule_tasks(tasks, capacities)
        wall_ms = sched.makespan_ticks / TICKS_PER_MS
    else:
        capacities = {"pi": 1, "rsp": 1, "cpu": 1}
        comp_ms = rsp_window_ms(plan)
        pi_window_ms = pi_ms
        if plan.pipelining:
            # Steady-state period from the unrolled chain: makespan(n) is
            # fill + (n-1) * period, so the period is makespan(3)-makespan(2).
            schedules = [schedule_tasks(_rsp_tasks(plan, pi_ms, cpu_ms, tokens=n),
                                        capacities) for n in (1, 2, 3)]
            wall_ms = ((schedules[2].makespan_ticks - schedules[1].makespan_ticks)
                       / TICKS_PER_MS)
            first_token_ms = schedules[0].makespan_ticks / TICKS_PER_MS
            sched = schedules[2]
        else:
            sched = schedule_tasks(_rsp_tasks(plan, pi_ms, cpu_ms), capacities)
            wall_ms = sched.makespan_ticks / TICKS_PER_MS

    serial_ms = pi_window_ms + comp_ms + cpu_ms
    if plan.pipelining and plan.gemv != "cpu":
        first_ms = 131_072 / plan.pi_Bps * 1000.0
        bound_ms = max(pi_window_ms, first_ms + comp_ms, first_ms + cpu_ms)
        critical = "PI stream (prefetch)" if pi_window_ms >= max(first_ms + comp_ms,
                                                                first_ms + cpu_ms) else "CPU/RSP"
    else:
        bound_ms = serial_ms
        critical = "CPU matvec" if plan.gemv == "cpu" else "PI + RSP + CPU (serial)"

    return {
        "schema": "tick.pebble25.token.v1",
        "scenario": plan.name,
        "plan": asdict(plan),
        "evidence": "SIM-TICK",
        "wall_ms": wall_ms,
        "first_token_ms": first_token_ms,
        "s_per_token": wall_ms / 1000.0,
        "tok_per_s": 1000.0 / wall_ms,
        "critical_path": critical,
        "analytic_serial_ms": serial_ms,
        "analytic_overlap_bound_ms": bound_ms,
        "components_ms": {
            "pi_stream": pi_window_ms,
            "gemv": comp_ms,
            "cpu_non_gemv": cpu_ms,
            "cpu_matvec": CPU_GEMV_MS if plan.gemv == "cpu" else 0.0,
        },
        "stream_B": plan.stream_B(),
        "pack_B": plan.pack_B(),
        "pinned_B": plan.pinned_B(),
        "pi_Bps": plan.pi_Bps,
        "ram": ram(plan),
        "tasks": len(sched.spans),
        "resource_utilization": dict(sched.resource_utilization),
        "component_evidence": {
            "pi_stream": ("PHYSICAL rate" if plan.pack == "w6" else "ANALYTIC rate (CP-SAT idle)"),
            "gemv": ("SIM-PIPE v2, unvalidated" if plan.gemv == "rsp_v2" else "ANALYTIC, EMU share x PW6 wall"),
            "cpu_non_gemv": "ANALYTIC, PW6 residual",
            "whole_token": "SIM-TICK, unvalidated",
        },
    }


def plans() -> dict[str, PebblePlan]:
    """The measured build and the three build steps.  Default OFF."""
    return {
        "current_pw6": PebblePlan(
            name="current_pw6", pack="w6", gemv="cpu", pipelining=False,
            pi_Bps=PI_W6_DEMO_Bps, stage_B=STAGE_256K),
        "a_rsp_only": PebblePlan(
            name="a_rsp_only", pack="w6", gemv="rsp_v2", pins=(),
            pipelining=False, pi_Bps=PI_W6_DEMO_Bps if _OLD else pwd0.rate(), stage_B=STAGE_256K),
        "b_pins_strict": PebblePlan(
            name="b_pins_strict", pack="policy5", gemv="rsp_v2", pins=B_PINS,
            pipelining=False, pi_Bps=PI_IDLE_Bps, stage_B=STAGE_256K),
        "c_pins_pipe": PebblePlan(
            name="c_pins_pipe", pack="policy5", gemv="rsp_v2", pins=B_PINS,
            pipelining=True, pi_Bps=PI_IDLE_Bps, stage_B=CPSAT["B_buffer_B"]),
    }


def ledger_check() -> dict[str, Any]:
    """The measured wall against the frozen ledger prediction."""
    measured = PW6_WALL_MS / 1000.0
    ratio = measured / LEDGER_S_PER_TOKEN
    return {
        "evidence": "PHYSICAL vs frozen prediction",
        "ledger_s_per_token": LEDGER_S_PER_TOKEN,
        "measured_s_per_token": measured,
        "ratio": ratio,
        "delta_pct": (ratio - 1.0) * 100.0,
        "why_not_falsified": ("PW6 decodes on the VR4300 CPU loop; the ledger "
                              "prices the RSP/PI path. CPU matvec is "
                              f"{CPU_GEMV_MS:.0f} ms of the {PW6_WALL_MS:.0f} ms wall."),
    }


def cpu_non_gemv_resolution() -> dict[str, Any]:
    """Bracket the EMU non-GEMV CPU work against the CP-SAT CPU chain."""
    return {
        "evidence": {"emu": "EMULATOR", "cpsat": "SIM-CPSAT", "pw6": "ANALYTIC on PHYSICAL"},
        "emu_non_gemv_non_pi_ms": EMU_NON_GEMV_MS,
        "emu_mamba_ms": EMU_MAMBA_MS,
        "emu_attention_ms": EMU_ATTN_MS,
        "pw6_residual_ms": CPU_NON_GEMV_MS,
        "cpsat_central_ms": CPSAT["cpu_central_s"] * 1000.0,
        "cpsat_high_ms": CPSAT["cpu_high_s"] * 1000.0,
        "believed_central_ms": CPU_NON_GEMV_MS,
        "bracket_ms": (CPSAT["cpu_central_s"] * 1000.0, CPSAT["cpu_high_s"] * 1000.0),
        "why": ("EMU ms are Ares CPU-only on the unpinned W6 ROM: interpreter "
                "overhead plus a different pack/conv path; they support the high "
                "side, not the CP-SAT central. The PW6 residual is physical and "
                "sits between them."),
        "consequence": ("0.8444 s/token needs CPU + RSP under the PI window; "
                        "0.613 + 0.131 s fits with ~100 ms margin, 0.798 + 0.131 "
                        "does not."),
    }


def sensitivity() -> dict[str, Any]:
    """PI-rate and CPU-chain sensitivity for the (c) plan."""
    plan = plans()["c_pins_pipe"]
    comp_ms = rsp_window_ms(plan)
    rates = {
        "idle": PI_IDLE_Bps,
        "cpu": PI_CPU_Bps,
        "spdma": PI_SPDMA_Bps,
        "recorded_pw6_demo_17.19": PI_W6_DEMO_Bps,
    }
    pi_rows = {}
    for label, rate in rates.items():
        pi_ms = plan.stream_B() / rate * 1000.0
        first_ms = 131_072 / rate * 1000.0
        wall = max(pi_ms, first_ms + comp_ms, first_ms + CPU_NON_GEMV_MS + RSP_CPU_CONVERSION_MS)
        pi_rows[label] = {"pi_Bps": rate, "s_per_token": wall / 1000.0}
    cpu_rows = {}
    for label, cpu_s in (("cpsat_central", CPSAT["cpu_central_s"]),
                         ("pw6_residual", CPU_NON_GEMV_MS / 1000.0),
                         ("cpsat_high", CPSAT["cpu_high_s"])):
        first_ms = 131_072 / PI_IDLE_Bps * 1000.0
        wall = max(plan.stream_B() / PI_IDLE_Bps * 1000.0,
                   first_ms + comp_ms, first_ms + cpu_s * 1000.0 + RSP_CPU_CONVERSION_MS)
        cpu_rows[label] = {"cpu_s": cpu_s, "s_per_token": wall / 1000.0}
    return {"evidence": "SIM-TICK sensitivity", "pi_rate": pi_rows, "cpu_chain": cpu_rows}


def summary() -> dict[str, Any]:
    """Everything the report needs, with labels kept on each entry."""
    priced = {name: price(p) for name, p in plans().items()}
    ledger_pins_ram = ram(PebblePlan(
        name="ledger_pins_check", pack="policy5", gemv="rsp_v2",
        pins=LEDGER_PIN, pipelining=False, pi_Bps=PI_IDLE_Bps,
        stage_B=STAGE_256K))
    return {
        "schema": "tick.pebble25.summary.v1",
        "model": MODEL,
        "takeover_model": TAKEOVER_MODEL,
        "scenarios": priced,
        "ledger": ledger_check(),
        "cpsat": CPSAT,
        "cpu_non_gemv": cpu_non_gemv_resolution(),
        "sensitivity": sensitivity(),
        "pin_sets": {
            "B_pins": {"names": list(B_PINS), "B": sum(tile_bytes(m) for m in MATRICES if m[0] in B_PINS)},
            "ledger_pins": {"names": list(LEDGER_PIN), "ledger_B": LEDGER_PIN_B,
                            "v2_tiles_B": sum(tile_bytes(m) for m in MATRICES if m[0] in LEDGER_PIN)},
            "ledger_pins_ram": ledger_pins_ram,
        },
        "unvalidated": [
            "v2 RSP GEMV cycles: SIM-PIPE-UNVALIDATED; no console/Ares cycle count",
            "policy-reader PI rate under the RSP/CPU mix: 19.47 idle vs 17.19 demo (MB/s decimal)",
            "CPU non-GEMV serial chain: 0.613 s PW6 residual vs 0.476 central / 0.909 high CP-SAT",
            "prologue (4 cycles/value) and RSPQ (21.3 us) are ANALYTIC/upper-bound",
            "B pin set fits strict RAM by 272 B; code/stack/scratch/alignment are not in the model",
            "SP DMA 150 MB/s under CPU streams (loaded 150-225; high is ANALYTIC margin)",
            "whole-token SIM-TICK wall is unvalidated until the RSP kernel runs on console",
        ],
    }


def table_markdown() -> str:
    data = summary()
    rows = ["| Scenario | s/token | tok/s | critical path | stream B | RAM / strict |",
            "|---|---:|---:|---|---:|---|"]
    for name, p in data["scenarios"].items():
        r = p["ram"]
        rows.append(f"| {name} | {p['s_per_token']:.4f} | {p['tok_per_s']:.3f} | "
                    f"{p['critical_path']} | {p['stream_B']:,} | "
                    f"{r['total_B']:,} / {r['strict_status']} |")
    return "\n".join(rows)


def main() -> None:
    import json
    print(table_markdown())
    print()
    print(json.dumps(summary(), indent=1, default=str))


if __name__ == "__main__":
    main()
