"""G3 synthetic physical-runtime Tick model, not the old MoE stand-in.

Deterministic integer CP0 (46.875 MHz) resource-event scheduling. Every PI
load has shared and expert phases; the source's ring has three slots and
2 passes per layer. SP_DMA uses a *physically measured exposed tile penalty*,
not a measured bus occupancy. See the companion research note for limits.

No console, model server, source build or private receipt is touched by
simulation. Only the pass-26 total is used for calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Iterable

from codesign import pwd0
from .g3_runtime import GROUPS, GROUP_BYTES, INPUT_ROW_BYTES, SD_BYTES

HZ = 46_875_000
RSP_HZ = 62_500_000
PI_BPS = 19_460_000 if pwd0.replaying("pwd4") else pwd0.rate()
PI_DMA_FIXED_MS = 0.22  # 64KiB sweep intercept, EXTRAPOLATED to long G3 reads
RSP_BODY_PAIR_CLK = 514  # Ares body-only 32 outputs x 64 inputs
RSP_BODY_OLD_CLK = 803
SP_DMA_EXPOSED_CLK = 118.09  # physical production-faithful arm above nodma
F = 704
EXPERT_F = 640
D = 512
PASS_COUNT = GROUPS * 2 * 2
OUTPUT_ROWS_PER_PASS = 512 + 128 + 128 + 512 + (2 * F + 512) + (2 * EXPERT_F + 512)
# Old profile walls: CPU-side stage proxies, NOT exclusive CPU counters.
CPU_NORM_QUANT_MS = (34.756 + 38.399) / PASS_COUNT
CPU_ROPE_STORE_MS = (8.627 + 3.007) / PASS_COUNT
CPU_SOFTMAX_MS = 126.750 / PASS_COUNT
CPU_ATTN_QUANT_MS = 13.770 / PASS_COUNT
CPU_ATTN_FINISH_MS = 3.463 / PASS_COUNT
CPU_SHARED_ACT_MS = 74.333 / PASS_COUNT * .58
CPU_EXPERT_ACT_MS = 74.333 / PASS_COUNT * .42
CPU_EPILOGUE_PER_ROW_MS = 29.381 / (PASS_COUNT * OUTPUT_ROWS_PER_PASS)
CPU_HEAD_MS = 44.152 - 17.805   # measured *queue wait*, not true RSP-only time
# Source rank_head.h requires rank-A conversion+quant before rank-B: its
# share of the legacy CPU head stage is unmeasured. This fixed 20% proxy is an
# assumption, NOT fitted on held-outs.
CPU_HEAD_PREP_FRAC = .20
CPU_ENGRAM_MS = 6.591 - 3.962
SD_JOB_MS = 6.722  # older real Engram G3 physical stage, not a pass26 isolated SD bus
CALIBRATION_TOTAL_MS = 817.8  # pass-26 817.796/817.776; rounded owner anchor

MATRICES = (
    ("q", 512, 512), ("k", 128, 512), ("v", 128, 512),
    ("o", 512, 512), ("wg", F, 512), ("wu", F, 512),
    ("wd", 512, F), ("eg", EXPERT_F, 512),
    ("eu", EXPERT_F, 512), ("ed", 512, EXPERT_F),
)
# 2 loads per group, two recurrent visits to each; no double streaming.
GROUP_PER_LOAD = {k: v // 2 for k, v in GROUP_BYTES.items()}
SHARED_BYTES = sum(GROUP_PER_LOAD[x] for x in ("attention", "shared_ffn", "norm_step"))
EXPERT_BYTES = GROUP_PER_LOAD["selected_expert"]
assert SHARED_BYTES + EXPERT_BYTES == 1_378_688
assert (SHARED_BYTES + EXPERT_BYTES) * 10 == 13_786_880


def ticks(ms: float) -> int:
    return round(ms * HZ / 1000)


def ms(value: int) -> float:
    return value * 1000 / HZ


@dataclass(frozen=True)
class Config:
    name: str = "pass26"
    paired: bool = True
    tile_fence: bool = True
    ffn_tile: bool = True
    attention_pipeline: bool = True
    expert_overlap: bool = True
    input_priority: bool = True
    ring_regions: bool = True
    runtime_guard: bool = True
    # No per-run link-layout or guard residual can be fitted from held-outs.
    extra_head_cpu_ms: float = 0.0
    pi_bps: float = PI_BPS
    pi_dma_fixed_ms: float = PI_DMA_FIXED_MS
    # Counterfactual schedule knobs, NOT claimed safe/available runtime flags.
    sd_prefetched: bool = False
    key_value_parallel: bool = False
    epilogue_overlap_multiplier: float = 1.0
    shared_early_retire: bool = False
    sp_dma_exposed_factor: float = 1.0
    head_tail_pipeline: bool = False


PASS26 = Config()
# Source flags, not fitted observations. Layout/guard confound pass24/25.
HOLDOUT_CONFIGS: dict[str, Config] = {
    "pass22_fence": Config("pass22_fence", paired=False, ffn_tile=False,
                           input_priority=False, ring_regions=False,
                           runtime_guard=False),
    "pass24_guard": Config("pass24_guard", paired=False, ffn_tile=False,
                           ring_regions=False),
    "pass25_regions": Config("pass25_regions", paired=False, ffn_tile=False),
    "pass23_priority": Config("pass23_priority", paired=False, ffn_tile=False,
                              ring_regions=False, runtime_guard=False),
    "paired_unfenced": Config("paired_unfenced", tile_fence=False,
                              ffn_tile=False, input_priority=False,
                              ring_regions=False, runtime_guard=False),
    "paired_fence": Config("paired_fence", ffn_tile=False,
                           ring_regions=False, runtime_guard=False),
    "paired_ffn_tile": Config("paired_ffn_tile", ring_regions=False,
                              runtime_guard=False),
}


@dataclass(frozen=True)
class Event:
    name: str
    resources: tuple[str, ...]
    start: int
    end: int
    deps: tuple[str, ...]
    parent: str | None
    kind: str = ""
    size: int = 0


@dataclass(frozen=True)
class Result:
    config: Config
    total_ms: float
    events: tuple[Event, ...]
    busy_ms: dict[str, float]
    busy_frac: dict[str, float]
    critical_path: tuple[str, ...]
    critical_ms: float
    pi_weight_bytes: int
    pi_weight_dma: int
    cpu_scale: float
    status: str

    def named(self, name: str) -> Event:
        return next(e for e in self.events if e.name == name)


class Tick:
    """Earliest-eligible deterministic resource-event scheduler.

    A resource is exclusive; dependencies and its previous owner form a DAG.
    Pass scheduling is source-order. All times and tie breaks are integer ticks.
    The parent edge with the latest completion reconstructs the critical path.
    """
    def __init__(self, cpu_scale: float = 1.0):
        if not 0 <= cpu_scale <= 1:
            raise ValueError("invalid CPU proxy scale")
        self.cpu_scale = cpu_scale
        self.events: dict[str, Event] = {}
        self.resource_end: dict[str, int] = {}
        self.resource_owner: dict[str, str] = {}

    def add(self, name: str, resources: str | Iterable[str], duration_ms: float,
            deps: Iterable[str] = (), kind: str = "", size: int = 0) -> str:
        resources = (resources,) if isinstance(resources, str) else tuple(resources)
        deps = tuple(dict.fromkeys(d for d in deps if d is not None))
        if (name in self.events or duration_ms < 0 or len(resources) != len(set(resources))
                or any(d not in self.events for d in deps)):
            raise ValueError("invalid event: " + name)
        candidates = [(self.events[d].end, d) for d in deps]
        candidates += [(self.resource_end.get(r, 0), self.resource_owner.get(r))
                       for r in resources]
        # Stable insertion-order tie, all events are already in source order.
        ready, parent = max(candidates, key=lambda x: x[0], default=(0, None))
        # CPU walls came from a different, pre-optimization physical build.
        # Only this common, unidentifiable scale is fit against pass26.
        effective_ms = duration_ms * self.cpu_scale if kind == "cpu" else duration_ms
        end = ready + ticks(effective_ms)
        self.events[name] = Event(name, resources, ready, end, deps, parent, kind, size)
        for r in resources:
            self.resource_end[r] = end
            self.resource_owner[r] = name
        return name

    def result(self, config: Config, final: str) -> Result:
        finish = self.events[final].end
        busy = {r: ms(sum(e.end - e.start for e in self.events.values()
                          if r in e.resources)) for r in self.resource_end}
        # PI weight excludes cart ownership by SD/USB and input-row transfers.
        busy["pi_weight"] = ms(sum(e.end - e.start for e in self.events.values()
                                  if e.kind == "pi_weight"))
        # SP DMA = exposed penalty proxy, not a utilization measurement.
        busy["sp_dma_exposed"] = busy.get("sp_dma", 0.)
        wall = ms(finish)
        path = []
        n = final
        while n is not None:
            path.append(n)
            n = self.events[n].parent
        path.reverse()
        events = tuple(self.events.values())
        return Result(
            config, wall, events, busy,
            {k: v / wall if wall else 0 for k, v in busy.items()},
            tuple(path), wall, sum(e.size for e in events if e.kind == "pi_weight"),
            sum(e.kind == "pi_weight" for e in events), self.cpu_scale,
            "CALIBRATED-ON-PASS26" if config == PASS26 else "EXTRAPOLATED"
        )


def _gemv(s: Tick, prefix: str, rows: int, cols: int, dep: str,
          cfg: Config, tiled: bool = True,
          head_chunk_cpu_ms: float = 0.) -> str:
    """32-output fences: output DMA must finish before completed-tile epilogue.

    Each tile has ceil(cols/64) groups; SP DMA is modeled by its measured
    *exposed* cost, serialized after RSP issue for conservative dependency.
    This is NOT 118 cycles of independently observed SP-DMA busy time.
    """
    if rows % 32 or cols % 64:
        raise ValueError("unpriced matrix geometry")
    k = cols // 64
    body = RSP_BODY_PAIR_CLK if cfg.paired else RSP_BODY_OLD_CLK
    prev = dep
    epilogues = []
    for tile in range(rows // 32):
        r = s.add(f"{prefix}.rsp{tile}", "rsp",
                  1000 * k * body / RSP_HZ, (prev,), "rsp")
        d = s.add(f"{prefix}.sp{tile}", "sp_dma",
                  1000 * k * SP_DMA_EXPOSED_CLK * cfg.sp_dma_exposed_factor / RSP_HZ,
                  (r,), "sp_dma")
        if tiled and cfg.tile_fence:
            # Output 128B DMA and counter are fenced before CPU reads it.
            e = s.add(f"{prefix}.epi{tile}", "cpu",
                      CPU_EPILOGUE_PER_ROW_MS * 32 *
                      cfg.epilogue_overlap_multiplier, (d,), "cpu")
            if head_chunk_cpu_ms:
                # Speculative in-order CPU logit reduction for each completed
                # rank-head tile, before the RSP finishes later tiles.
                e = s.add(f"{prefix}.logit{tile}", "cpu",
                          head_chunk_cpu_ms, (e,), "cpu")
            epilogues.append(e)
        prev = d
    if tiled and cfg.tile_fence:
        return s.add(prefix + ".complete", (), 0, (prev, epilogues[-1]),
                     "fence")
    return s.add(prefix + ".epi", "cpu",
                 CPU_EPILOGUE_PER_ROW_MS * rows *
                 cfg.epilogue_overlap_multiplier, (prev,), "cpu")


def _attention(s: Tick, prefix: str, dep: str, cfg: Config) -> str:
    """Source attention_pipeline.h: first two keys, h+2 after h CPU, values queued."""
    if cfg.attention_pipeline:
        keys: dict[int, str] = {}
        for h in range(2):
            keys[h] = s.add(f"{prefix}.key{h}", "rsp", 0.17, (dep,), "rsp")
        values = []
        for h in range(8):
            hcpu = s.add(f"{prefix}.softmax{h}", "cpu",
                         (CPU_SOFTMAX_MS + CPU_ATTN_QUANT_MS) / 8,
                         (keys[h],), "cpu")
            if cfg.key_value_parallel:
                values.append(s.add(f"{prefix}.value{h}", "rsp", 0.175,
                                    (hcpu,), "rsp"))
            if h + 2 < 8:
                keys[h + 2] = s.add(f"{prefix}.key{h+2}", "rsp",
                                    0.17, (hcpu,), "rsp")
            if not cfg.key_value_parallel:
                values.append(s.add(f"{prefix}.value{h}", "rsp", 0.175,
                                    (hcpu,), "rsp"))
        last = s.add(prefix + ".value_join", (), 0, values, "fence")
    else:
        key = s.add(prefix + ".all_keys", "rsp", 8 * .17, (dep,), "rsp")
        cpu = s.add(prefix + ".all_softmax", "cpu",
                    CPU_SOFTMAX_MS + CPU_ATTN_QUANT_MS, (key,), "cpu")
        last = s.add(prefix + ".all_values", "rsp", 8 * .175, (cpu,), "rsp")
    return s.add(prefix + ".finish", "cpu", CPU_ATTN_FINISH_MS, (last,), "cpu")


def _pass(s: Tick, idx: int, load: str, cfg: Config) -> tuple[str, str]:
    """One recurrent layer pass; return shared-down completion and full retire."""
    p = f"p{idx:02d}"
    c = s.add(p + ".norm_q", "cpu", CPU_NORM_QUANT_MS / 2, (load,), "cpu")
    for name, rows, cols in MATRICES[:3]:
        c = _gemv(s, p + "." + name, rows, cols, c, cfg)
    c = s.add(p + ".rope_kv", "cpu", CPU_ROPE_STORE_MS, (c,), "cpu")
    c = _attention(s, p + ".attention", c, cfg)
    c = _gemv(s, p + ".o", 512, 512, c, cfg)
    c = s.add(p + ".norm_ffn", "cpu", CPU_NORM_QUANT_MS / 2, (c,), "cpu")
    # The 2 shared gate/up calls can use the opt-in tiled epilogue.
    fcfg = cfg if cfg.ffn_tile else replace(cfg, tile_fence=False)
    c = _gemv(s, p + ".wg", F, 512, c, fcfg)
    c = _gemv(s, p + ".wu", F, 512, c, fcfg)
    if cfg.expert_overlap:
        # Expert gate/up are independent of shared SwiGLU (ffn_overlap.h).
        eg = _gemv(s, p + ".eg", EXPERT_F, D, c, replace(cfg, tile_fence=False))
        eu = _gemv(s, p + ".eu", EXPERT_F, D, eg, replace(cfg, tile_fence=False))
        sw = s.add(p + ".swiglu_shared", "cpu", CPU_SHARED_ACT_MS, (c,), "cpu")
    else:
        sw = s.add(p + ".swiglu_shared", "cpu", CPU_SHARED_ACT_MS, (c,), "cpu")
        eg = _gemv(s, p + ".eg", EXPERT_F, D, sw, cfg)
        eu = _gemv(s, p + ".eu", EXPERT_F, D, eg, cfg)
    down = _gemv(s, p + ".wd", D, F, sw, cfg)
    # The split ring allows the NEXT shared prefix after shared down completes,
    # but requires full retirement of the old expert rear for the NEXT expert.
    shared = s.add(p + ".shared_retired", (), 0, (down,), "ring_fence")
    eact = s.add(p + ".swiglu_expert", "cpu", CPU_EXPERT_ACT_MS,
                 (eu, down), "cpu")
    ed = _gemv(s, p + ".ed", D, EXPERT_F, eact, cfg)
    full = s.add(p + ".retired", "cpu", .12, (ed,), "cpu")
    return shared, full


def _simulate(cfg: Config, cpu_scale: float) -> Result:
    if (cfg.pi_bps <= 0 or cfg.pi_dma_fixed_ms < 0 or
            cfg.sp_dma_exposed_factor < 0):
        raise ValueError("invalid physical service time")
    if cfg.head_tail_pipeline and not cfg.tile_fence:
        raise ValueError("head-tail pipeline requires completed tile fences")
    s = Tick(cpu_scale)

    def transfer(name: str, b: int, dep: str):
        return s.add(name, "pi", b * 1000 / cfg.pi_bps + cfg.pi_dma_fixed_ms,
                     (dep,), "pi_weight", b)

    load: dict[int, str] = {}

    def schedule_load(k: int, shared_release: str, full_release: str):
        # One PI transfer at once; shared/expert phases are distinct.
        x = transfer(f"load{k:02d}.shared", SHARED_BYTES, shared_release)
        load[k] = transfer(f"load{k:02d}.expert", EXPERT_BYTES,
                           s.add(f"load{k:02d}.expert_allowed", (), 0,
                                 (x, full_release), "ring_fence"))

    begin = s.add("token.begin", (), 0, (), "fence")
    if cfg.input_priority:
        sd = s.add("token.sd_usb", ("pi", "sd_usb"),
                   0. if cfg.sd_prefetched else SD_JOB_MS,
                   (begin,), "sd_usb", SD_BYTES)
        row = s.add("token.input_pi", "pi",
                    INPUT_ROW_BYTES * 1000 / cfg.pi_bps +
                    cfg.pi_dma_fixed_ms, (sd,), "input_pi", INPUT_ROW_BYTES)
        inp = s.add("token.input_decode", "cpu", .35, (row,), "cpu")
        for k in range(3):
            schedule_load(k, inp, inp)
    else:
        # In the old chain one already-issued load can delay the deferred SD
        # job and the 272B input: source guest_binding.h / sd_token_start.
        schedule_load(0, begin, begin)
        sd = s.add("token.sd_usb", ("pi", "sd_usb"), SD_JOB_MS,
                   (load[0],), "sd_usb", SD_BYTES)
        row = s.add("token.input_pi", "pi",
                    INPUT_ROW_BYTES * 1000 / cfg.pi_bps +
                    cfg.pi_dma_fixed_ms, (sd,), "input_pi", INPUT_ROW_BYTES)
        inp = s.add("token.input_decode", "cpu", .35, (row,), "cpu")
        for k in (1, 2):
            schedule_load(k, inp, inp)

    prior = inp
    for g in range(GROUPS):
        for loop in range(2):
            for layer in range(2):
                k = g * 2 + layer
                idx = 4 * g + 2 * loop + layer
                ready = s.add(f"pass{idx:02d}.ready", (), 0,
                              (prior, load[k]), "fence")
                if loop == 0:
                    ready = s.add(f"pass{idx:02d}.map", "cpu", .15,
                                  (ready,), "cpu")
                shared, full = _pass(s, idx, ready, cfg)
                prior = full
                if loop == 1 and k + 3 < GROUPS * 2:
                    # Slot k%3 may be overwritten only after its final pass,
                    # or the shared prefix after its shared down (regions).
                    schedule_load(k + 3, shared if cfg.ring_regions else full,
                                  shared if cfg.shared_early_retire else full)
    # Real Engram projection, resident rank-head factors and final CPU.
    eng_cpu = s.add("token.engram_cpu", "cpu", CPU_ENGRAM_MS, (prior, sd), "cpu")
    eng = _gemv(s, "token.engram_projection", 1024, D, eng_cpu, cfg)
    head_a = _gemv(s, "token.rank_a", 128, D, eng, cfg)
    head_prep = s.add("token.head_rank_quant", "cpu",
                      CPU_HEAD_MS * CPU_HEAD_PREP_FRAC, (head_a,), "cpu")
    head_b = _gemv(s, "token.rank_b", 16384, 128, head_prep, cfg,
                   head_chunk_cpu_ms=(CPU_HEAD_MS * (1 - CPU_HEAD_PREP_FRAC)
                                      / (16384 // 32)
                                      if cfg.head_tail_pipeline else 0.))
    head = s.add("token.head_cpu", "cpu",
                 (0. if cfg.head_tail_pipeline else
                  CPU_HEAD_MS * (1 - CPU_HEAD_PREP_FRAC)) +
                 cfg.extra_head_cpu_ms, (head_b,), "cpu")
    final = s.add("token.bookkeeping_and_sync", (), 0.,
                  (head,), "fence")
    return s.result(cfg, final)


@lru_cache(maxsize=4)
def calibrate(target_ms: float = CALIBRATION_TOTAL_MS) -> float:
    """Fit ONE common CPU-wall proxy scale using pass26 total, no held-outs."""
    lo, hi = 0., 1.
    at_lo, at_hi = _simulate(PASS26, lo).total_ms, _simulate(PASS26, hi).total_ms
    if not at_lo <= target_ms <= at_hi:
        raise ValueError(f"pass26 {target_ms:.3f} not bracketed by "
                         f"{at_lo:.3f}..{at_hi:.3f} ms")
    for _ in range(30):
        mid = (lo + hi) / 2
        if _simulate(PASS26, mid).total_ms < target_ms:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate(cfg: Config = PASS26, *, cpu_scale: float | None = None) -> Result:
    return _simulate(cfg, calibrate() if cpu_scale is None else cpu_scale)


def opportunities(base: Config = PASS26, *,
                  cpu_scale: float | None = None) -> list[tuple[str, float]]:
    """One-change-at-a-time *upper-bound* overlap counterfactuals.

    These are scheduling ideals, not bit-exact implementations or summed gains.
    No held-out run total is used.
    """
    if cpu_scale is None:
        cpu_scale = calibrate()
    baseline = simulate(base, cpu_scale=cpu_scale).total_ms
    plans = {
        "Fully hide exposed SP-DMA penalty (upper bound)": ("sp_dma_exposed_factor", 0.),
        "Pipeline in-order rank-head CPU with finished tiles (speculative)": ("head_tail_pipeline", True),
        "Hide remaining CPU tile epilogues (upper bound)": ("epilogue_overlap_multiplier", 0.),
        "Speculative SD job prefetched before token (unsafe without new dependency proof)": ("sd_prefetched", True),
        "Speculative value/key RSP reorder (needs CRC gate)": ("key_value_parallel", True),
        "Additional expert rear buffer for early overwrite (requires RDRAM)": ("shared_early_retire", True),
        "Remove PI DMA fixed setup (hardware upper bound)": ("pi_dma_fixed_ms", 0.),
    }
    ranked = []
    for name, (key, value) in plans.items():
        trial = simulate(replace(base, **{key: value}), cpu_scale=cpu_scale)
        ranked.append((name, max(0., baseline - trial.total_ms)))
    return sorted(ranked, key=lambda x: -x[1])


def score_heldouts(targets: dict[str, float], *,
                   cpu_scale: float | None = None) -> tuple[str, dict[str, dict[str, float]]]:
    """Score frozen configs, without reading results or changing calibration.

    Call only AFTER the simulation parameters/configs are frozen.
    This legacy panel has no trace provenance and is never validation; use
    g3_edges.validation_gate with independently ingested physical captures.
    """
    if set(targets) != set(HOLDOUT_CONFIGS):
        raise ValueError("held-out panel must contain exactly the seven named runs")
    scale = calibrate() if cpu_scale is None else cpu_scale
    scored = {}
    for name, cfg in HOLDOUT_CONFIGS.items():
        measured = targets[name]
        if measured <= 0:
            raise ValueError("nonpositive held-out reference")
        predicted = simulate(cfg, cpu_scale=scale).total_ms
        signed = 100 * (predicted - measured) / measured
        scored[name] = {"predicted_ms": predicted, "measured_ms": measured,
                        "error_ms": predicted - measured, "error_pct": signed}
    # This legacy numerical panel contains no run/ROM/trace provenance.
    # It cannot satisfy g3_edges.validation_gate, regardless of error.
    return "EXTRAPOLATED", scored
