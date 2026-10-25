"""Tick SP-DMA term: PHYS-calibrated price of the SP DMA traffic inside one RSP GEMV tile.

Label SIM-TICK-PHYS-CALIBRATED. Unit: RSP clk (nominal 62.5 MHz) per 2,048-MAC tile above the
no-DMA control, convertible to CP0 Count ticks (x0.75).

Calibration source: the nine-arm `rsp_dma_hide_probe` ROM run twice on the physical console
(2026-10-24 19:21 and 19:22 PDT; notes 2026-10-24_rsp_dma_hide_arms_physical_v1.md and
2026-10-24_rsp_dma_stopwatch_physical_v1.md; summary numbers in sp_dma_phys_v1.json). Five
components are FIT, one per arm difference, from the arms pf8 / pf / pfact / pfhide / pfout8:
  issue8      = pf8 - nodma     wait-idle + 8 B async prefetch (the DMA instruction path)
  xfer1k      = pf - pf8        extra exposed cost of a 1 KiB transfer
  act_blocking= pfact - pf      blocking 128 B activation DMA-in at tile start
  issue128    = pfhide - pf     async 128 B DMA issue (activation prefetch)
  out_per8    = pfout8 - pf     128 B output DMA once per 8 tiles, counter path included
The arms all / pfout / prod are HELD OUT: they are predicted by composition and only compared
(sp_dma_heldout_v1.py), never used to fit. Composition adds two structural assumptions that the
held-out arms test:
  S1 direction symmetry: an async 128 B output DMA per tile costs issue128 (same issue path).
  S2 additivity: components add with no interaction. The measured interaction is NOT constant
     (all: -11.2 clk, prod: +2.3 clk), so S2 is the known weak point.

Extrapolation domain (anything else is EXTRAPOLATED or refused): one compute body of 867.05 clk
per tile, warm console, DMA sizes 8 B / 128 B / 1 KiB, fixed RDRAM addresses, output period 1 or
8 tiles, no pointer swap, no CPU RDRAM traffic during the run, activation/output DMA measured only
with the 1 KiB weight prefetch queued in the same tile. Absolute costs carry about +/-4 clk per
component of buffer-placement uncertainty (same ROM logic, other host-buffer addresses).

Default calibrated Tick is unchanged: the term affects a Calibration only through the opt-in
`dma_whatif_transform`, like vocab_whatif. Sum is untouched.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping

LABEL = "SIM-TICK-PHYS-CALIBRATED"
DATA = Path(__file__).with_name("sp_dma_phys_v1.json")
TICKS_PER_CLK = 0.75              # 46.875 MHz CP0 Count / 62.5 MHz nominal RSP clock (analysis.json: 33.1982 ticks = 44.264 clk)
CAL_ROM = "hide"                  # key in the data file
FIT_ARMS = ("pf8", "pf", "pfact", "pfhide", "pfout8")
HELD_OUT_ARMS = ("all", "pfout", "prod")
BODY_CLK = 867.05                 # no-DMA tile slope, hide ROM mean of two sessions
BODY_TOLERANCE = 0.05             # relative; DMA wait/exposure depends on body length, so beyond this it is EXTRAPOLATED
PLACEMENT_CLK = 4.0               # per DMA component, largest cross-ROM component difference (16.3 vs 20.3)
WEIGHTS = ("none", "8B", "1KiB")
ACTIVATIONS = ("resident", "blocking128", "async128")
OUTPUTS = ("none", "per_tile128", "per8_128")


@dataclass(frozen=True)
class DmaConfig:
    weight: str = "1KiB"          # next-tile weight prefetch issued each tile
    activation: str = "resident"  # resident = no per-tile activation DMA
    output: str = "none"          # per_tile128 = one 128 B output DMA per tile, per8_128 = once per 8 tiles

    def __post_init__(self):
        for value, allowed, name in ((self.weight, WEIGHTS, "weight"), (self.activation, ACTIVATIONS, "activation"),
                                     (self.output, OUTPUTS, "output")):
            if value not in allowed:
                raise ValueError(f"UNPRICED {name}={value!r}; measured values: {allowed}")


# The nine probe arms as configurations ("resident" = the activation is already in DMEM in the harness).
ARM_CONFIG = {
    "nodma": DmaConfig("none", "resident", "none"),
    "pf8": DmaConfig("8B", "resident", "none"),
    "pf": DmaConfig("1KiB", "resident", "none"),
    "pfact": DmaConfig("1KiB", "blocking128", "none"),
    "pfhide": DmaConfig("1KiB", "async128", "none"),
    "pfout": DmaConfig("1KiB", "resident", "per_tile128"),
    "pfout8": DmaConfig("1KiB", "resident", "per8_128"),
    "all": DmaConfig("1KiB", "blocking128", "per_tile128"),
    "prod": DmaConfig("1KiB", "async128", "per8_128"),
}
CONFIG_ARM = {cfg: arm for arm, cfg in ARM_CONFIG.items()}


def load_table(path: Path = DATA) -> dict:
    return json.loads(Path(path).read_text())


def rom_arms(table: dict, rom: str = CAL_ROM) -> dict[str, dict[str, float]]:
    """Per-arm {mean, ci95} in RSP clk above nodma: mean over sessions, CI = worst session."""
    sessions = table["roms"][rom]["sessions"].values()
    arms = {}
    for arm in next(iter(sessions))["arm_minus_nodma"]:
        rows = [s["arm_minus_nodma"][arm] for s in sessions]
        arms[arm] = {"mean": sum(r["mean_rsp_clk"] for r in rows) / len(rows),
                     "ci95": max(r["ci95_rsp_clk"] for r in rows)}
    return arms


def rom_causes(table: dict, rom: str = CAL_ROM) -> dict[str, dict[str, float]]:
    sessions = list(table["roms"][rom]["sessions"].values())
    out = {}
    for name in sessions[0].get("cause_deltas", {}):
        rows = [s["cause_deltas"][name] for s in sessions]
        out[name] = {"mean": sum(r["mean_rsp_clk"] for r in rows) / len(rows),
                     "ci95": max(r["ci95_rsp_clk"] for r in rows)}
    return out


@dataclass(frozen=True)
class Params:
    issue8: float
    xfer1k: float
    act_blocking: float
    issue128: float
    out_per8: float
    ci95: Mapping[str, float]
    source: str


_CAUSE_KEY = {"issue8": "dma_issue_path_pf8_minus_nodma", "xfer1k": "1KiB_transfer_exposure_pf_minus_pf8",
              "act_blocking": "blocking_128B_activation_pfact_minus_pf",
              "issue128": "hide_async_activation_issue_pfhide_minus_pf",
              "out_per8": "amortized_output_pfout8_minus_pf"}


def fit(table: dict | None = None, rom: str = CAL_ROM) -> Params:
    """Fit the five components from FIT_ARMS only (held-out arms are removed before any arithmetic)."""
    table = table or load_table()
    arms = {a: v["mean"] for a, v in rom_arms(table, rom).items() if a in FIT_ARMS}
    if set(arms) != set(FIT_ARMS):
        raise ValueError(f"fit arms missing: {sorted(set(FIT_ARMS) - set(arms))}")
    causes = rom_causes(table, rom)
    rom_meta = table["roms"][rom]
    return Params(
        issue8=arms["pf8"], xfer1k=arms["pf"] - arms["pf8"], act_blocking=arms["pfact"] - arms["pf"],
        issue128=arms["pfhide"] - arms["pf"], out_per8=arms["pfout8"] - arms["pf"],
        ci95={k: causes[v]["ci95"] for k, v in _CAUSE_KEY.items()},
        source=(f"{LABEL}: fit on arms {'/'.join(FIT_ARMS)} of rsp_dma_hide_probe ROM {rom_meta['rom_sha256'][:12]} "
                f"(probe commit {rom_meta['probe_commit']}), mean of {len(rom_meta['sessions'])} warm PHYS console sessions, "
                f"UNREVIEWED; held-out arms {'/'.join(HELD_OUT_ARMS)} not used"))


def compose(cfg: DmaConfig, p: Params) -> tuple[float, float, list[str]]:
    """(clk per tile, 95% CI by quadrature of component CIs, components priced)."""
    clk, cis, parts = 0.0, [], []

    def add(name, value, ci):
        nonlocal clk
        clk += value
        cis.append(ci)
        parts.append(name)

    if cfg.weight in ("8B", "1KiB"):
        add("weight_issue8", p.issue8, p.ci95["issue8"])
    if cfg.weight == "1KiB":
        add("weight_xfer1k", p.xfer1k, p.ci95["xfer1k"])
    if cfg.activation == "blocking128":
        add("act_blocking128", p.act_blocking, p.ci95["act_blocking"])
    elif cfg.activation == "async128":
        add("act_async128_issue", p.issue128, p.ci95["issue128"])
    if cfg.output == "per_tile128":
        add("out_per_tile128_S1_issue128", p.issue128, p.ci95["issue128"])     # S1: direction symmetry
    elif cfg.output == "per8_128":
        add("out_per8_128", p.out_per8, p.ci95["out_per8"])
    return clk, math.sqrt(sum(c * c for c in cis)), parts


@dataclass(frozen=True)
class SpDmaPrice:
    label: str
    config: DmaConfig
    clk_per_tile: float            # RSP clk, DMA cost above the no-DMA tile
    ticks_per_tile: float          # CP0 Count ticks (x0.75)
    status: str                    # MEASURED | COMPOSED | EXTRAPOLATED
    ci95_clk: float                # fit CI only (quadrature of component CIs); placement is separate
    placement_allowance_clk: float
    components: tuple
    extrapolation_notes: tuple     # reasons the price leaves the measured domain (status EXTRAPOLATED)
    caveats: tuple                 # standing limits that do not change the status
    calibration_source: str
    phys_arm: str | None           # probe arm that has exactly this configuration, if any
    phys_arm_role: str | None      # fit | held-out | control
    phys_clk: float | None         # PHYS arm-minus-nodma for that arm (hide ROM mean)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["config"] = dict(self.config.__dict__)
        d["components"] = list(self.components)
        d["extrapolation_notes"] = list(self.extrapolation_notes)
        d["caveats"] = list(self.caveats)
        return d


def _notes(cfg: DmaConfig, body_clk: float | None) -> list[str]:
    notes = []
    if cfg.weight != "1KiB" and (cfg.activation != "resident" or cfg.output != "none"):
        notes.append("activation/output DMA priced without the 1 KiB weight prefetch in the same tile; that queue context was not measured")
    if body_clk is not None and abs(body_clk / BODY_CLK - 1) > BODY_TOLERANCE:
        notes.append(f"tile body {body_clk:g} clk differs from the measured {BODY_CLK:g} clk by more than {BODY_TOLERANCE:.0%}; "
                     "DMA wait and exposure depend on body length and were measured at one length")
    return notes


def _caveats(cfg: DmaConfig) -> list[str]:
    caveats = ["warm console only; UNREVIEWED PHYS; absolute costs +/-%g clk per component of buffer-placement uncertainty" % PLACEMENT_CLK]
    if cfg.weight == "8B":
        caveats.append("8 B prefetch is the issue-path control arm, not a production configuration")
    if cfg.activation == "async128":
        caveats.append("no pointer swap modeled; a real double buffer adds at least 2 instructions per tile")
    if cfg.output == "per8_128":
        caveats.append("output period fixed at 8 tiles; counter path included in the price")
    return caveats


def price(cfg: DmaConfig, params: Params | None = None, *, table: dict | None = None,
          prefer_measured: bool = True, body_clk: float | None = None) -> SpDmaPrice:
    """Price the per-tile SP DMA of `cfg`.

    prefer_measured=True returns the PHYS arm mean when `cfg` is exactly one of the nine probe
    arms (status MEASURED). prefer_measured=False always composes from the five fitted components,
    which is how the held-out arms are predicted. Unknown option values raise (UNPRICED).
    """
    table = table or load_table()
    params = params or fit(table)
    arms = rom_arms(table)
    arms["nodma"] = {"mean": 0.0, "ci95": 0.0}
    notes = _notes(cfg, body_clk)
    arm = CONFIG_ARM.get(cfg)
    role = None if arm is None else ("control" if arm == "nodma" else "fit" if arm in FIT_ARMS else "held-out")
    composed, ci, parts = compose(cfg, params)
    if arm is not None and prefer_measured and not notes:
        clk, ci, status, parts = arms[arm]["mean"], arms[arm]["ci95"], "MEASURED", [f"phys_arm_{arm}"]
    else:
        clk, status = composed, ("EXTRAPOLATED" if notes else "COMPOSED")
    return SpDmaPrice(
        label=LABEL, config=cfg, clk_per_tile=clk, ticks_per_tile=clk * TICKS_PER_CLK, status=status,
        ci95_clk=ci, placement_allowance_clk=PLACEMENT_CLK * sum((cfg.weight != "none", cfg.activation != "resident", cfg.output != "none")),
        components=tuple(parts), extrapolation_notes=tuple(notes), caveats=tuple(_caveats(cfg)),
        calibration_source=params.source,
        phys_arm=arm, phys_arm_role=role, phys_clk=None if arm is None else arms[arm]["mean"])


def dma_whatif_transform(tiles_by_rsp_id: Mapping[int, int], base: DmaConfig, new: DmaConfig, *,
                         params: Params | None = None, allow_extrapolated: bool = False) -> Callable:
    """Opt-in Calibration -> Calibration: re-price the SP DMA of the named RSP commands from `base` to `new`.

    `tiles_by_rsp_id` gives the number of 2,048-MAC tiles of each RSP command (caller-supplied, e.g.
    rows*cols/2048 for a GEMV); only those commands change, by round(delta_clk * 0.75 * tiles) ticks.
    The calibrated durations already contain the base configuration's DMA, so this prices only the
    lever (base -> new). EXTRAPOLATED prices are refused unless allow_extrapolated.
    """
    table = load_table()
    params = params or fit(table)
    p_base, p_new = price(base, params, table=table), price(new, params, table=table)
    bad = [x for x in (p_base, p_new) if x.status == "EXTRAPOLATED"]
    if bad and not allow_extrapolated:
        raise ValueError("EXTRAPOLATED DMA price refused: " + "; ".join(n for x in bad for n in x.extrapolation_notes))
    delta_ticks_per_tile = (p_new.clk_per_tile - p_base.clk_per_tile) * TICKS_PER_CLK

    def apply(cal):
        missing = [i for i in tiles_by_rsp_id if i not in cal.rsp_ticks]
        if missing:
            raise ValueError(f"RSP command ids not in calibration: {missing}")
        rsp = dict(cal.rsp_ticks)
        for ident, tiles in tiles_by_rsp_id.items():
            new_ticks = round(rsp[ident] + delta_ticks_per_tile * tiles)
            if new_ticks <= 0:
                raise ValueError(f"re-priced RSP command {ident} is not positive: {new_ticks}")
            rsp[ident] = new_ticks
        return replace(cal, rsp_ticks=rsp)

    apply.delta_ticks_per_tile = delta_ticks_per_tile
    apply.base, apply.new = p_base, p_new
    return apply
