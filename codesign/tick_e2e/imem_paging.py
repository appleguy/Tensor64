"""Tick model of RSP IMEM page-load cost.

SIM, calibrated on MEASURED-PHYS console receipts (46.875 MHz ticks):
  codesign/tick_e2e/imem_page_probe_console_20261111.json  (halted 8 B - 4 KB,
      running loader, DMEM/PI competition)
  codesign/tick_e2e/imem_dma_probe_console_20261111.json   (v4 running loader
      8 B - 3840 B, launch-only control, unaligned sweep)

The halted fit uses the page probe. The running-loader fit pools both probes.
The DMA probe's halted-upload cells carry a larger apparatus/launch charge and
are not used for the halted curve. Lengths round up to 8 B; the unaligned
sweep is flat (49 ticks for every low-bit offset), so there is no penalty.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

TICK_HZ = 46_875_000
TICK_MS = 1000.0 / TICK_HZ
ROUND_BYTES = 8
IMEM_BYTES = 4096

_DIR = Path(__file__).resolve().parent
PAGE_RECEIPT_NAME = "imem_page_probe_console_20261111.json"
DMA_RECEIPT_NAME = "imem_dma_probe_console_20261111.json"
PAGE_RECEIPT = _DIR / PAGE_RECEIPT_NAME
DMA_RECEIPT = _DIR / DMA_RECEIPT_NAME
PAGE_RECEIPT_REL = f"codesign/tick_e2e/{PAGE_RECEIPT_NAME}"
DMA_RECEIPT_REL = f"codesign/tick_e2e/{DMA_RECEIPT_NAME}"
EVIDENCE = "SIM calibrated on MEASURED-PHYS"

PAGER_RECEIPT_NAME = "imem_paging_console_20261111.json"
PAGER_RECEIPT = _DIR / PAGER_RECEIPT_NAME
PAGER_RECEIPT_REL = f"codesign/tick_e2e/{PAGER_RECEIPT_NAME}"
# Raw CLOCK line of that run (T64PAGE,CLOCK): dpc_delta=7615 over count_delta=5754,
# so one Count tick is 1.3235 DPC cycles (nominal 62.5 MHz / 46.875 MHz = 1.3333).
DPC_PER_TICK = 7615 / 5754

MODES = ("halted", "running", "pager")


class ImemPageError(ValueError):
    """Invalid page, window or schedule input."""


def round_up_8(size_bytes: int) -> int:
    """Physical transfer span: one 8 B unit minimum, otherwise round up."""
    if size_bytes < 0:
        raise ImemPageError("negative byte length")
    if size_bytes == 0:
        return ROUND_BYTES
    return ((size_bytes + ROUND_BYTES - 1) // ROUND_BYTES) * ROUND_BYTES


@dataclass(frozen=True)
class Measurement:
    mode: str
    size_bytes: int
    median_ticks: float
    min_ticks: float
    max_ticks: float
    receipt: str


@dataclass(frozen=True)
class ModeFit:
    mode: str
    fixed_ticks: float
    ticks_per_byte: float
    residuals: tuple[tuple[int, float, float], ...]
    band_low: float
    band_high: float
    receipts: tuple[str, ...]

    def predict_ticks(self, size_bytes: int) -> float:
        return self.fixed_ticks + self.ticks_per_byte * round_up_8(size_bytes)

    def interval_ticks(self, size_bytes: int) -> tuple[float, float]:
        base = self.predict_ticks(size_bytes)
        return base + self.band_low, base + self.band_high


@dataclass(frozen=True)
class PageCost:
    requested_bytes: int
    padded_bytes: int
    mode: str
    base_ticks: float
    dmem_penalty_ticks: float
    pi_penalty_ticks: float
    total_ticks: float
    low_ticks: float
    high_ticks: float
    dmem_label: str
    pi_label: str
    evidence: str
    receipts: tuple[str, ...]

    @property
    def total_ms(self) -> float:
        return self.total_ticks * TICK_MS


@dataclass(frozen=True)
class Segment:
    name: str
    size_bytes: int


@dataclass(frozen=True)
class Window:
    name: str
    start_bytes: int
    size_bytes: int
    executing: bool = False


@dataclass(frozen=True)
class PageLoad:
    segment: str
    window: str
    issued_ahead: bool = False
    overlap_ticks: float = 0.0
    mode: str = "running"
    concurrent_dmem_dma: bool = False
    concurrent_pi: bool = False


@dataclass(frozen=True)
class LoadResult:
    segment: str
    window: str
    issued_ahead: bool
    cost: PageCost
    exposed_ticks: float

    @property
    def exposed_ms(self) -> float:
        return self.exposed_ticks * TICK_MS


@dataclass(frozen=True)
class ScheduleResult:
    loads: tuple[LoadResult, ...]
    exposed_ticks: float
    evidence: str
    receipts: tuple[str, ...]

    @property
    def exposed_ms_per_token(self) -> float:
        return self.exposed_ticks * TICK_MS


@dataclass(frozen=True)
class NetResult:
    net_ms_per_token: float
    break_even_calls: float
    paging_ms_per_token: float
    paging_ticks: float
    savings_ticks_per_token: float
    evidence: str
    receipts: tuple[str, ...]


def _load_receipt(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


def _page_measurements() -> list[Measurement]:
    data = _load_receipt(PAGE_RECEIPT)
    out = []
    for cell in data["pooled_cell_summaries"]:
        name = cell["cell"]
        if name == "halted_upload":
            mode = "halted"
        elif name == "running_loader":
            mode = "running"
        else:
            continue
        out.append(
            Measurement(
                mode=mode,
                size_bytes=round_up_8(int(cell["size_bytes"])),
                median_ticks=float(cell["median_ticks"]),
                min_ticks=float(cell["min_ticks"]),
                max_ticks=float(cell["max_ticks"]),
                receipt=PAGE_RECEIPT_REL,
            )
        )
    return out


def _pager_measurements() -> list[Measurement]:
    """Resident-pager loads (b-rx1p.3): issue->entry DPC converted to Count ticks."""
    data = _load_receipt(PAGER_RECEIPT)
    out = []
    for key, cell in data["per_size_dpc"].items():
        stat = cell["load_dpc"]
        out.append(
            Measurement(
                mode="pager",
                size_bytes=round_up_8(int(key.rstrip("B"))),
                median_ticks=float(stat["median"]) / DPC_PER_TICK,
                min_ticks=float(stat["min"]) / DPC_PER_TICK,
                max_ticks=float(stat["max"]) / DPC_PER_TICK,
                receipt=PAGER_RECEIPT_REL,
            )
        )
    return out


def _dma_measurements() -> list[Measurement]:
    data = _load_receipt(DMA_RECEIPT)
    out = []
    for cell in data["pooled_cell_summaries"]:
        if cell["cell"] != "running_loader":
            continue
        out.append(
            Measurement(
                mode="running",
                size_bytes=round_up_8(int(cell["parameters"]["size"])),
                median_ticks=float(cell["median_ticks"]),
                min_ticks=float(cell["min_ticks"]),
                max_ticks=float(cell["max_ticks"]),
                receipt=DMA_RECEIPT_REL,
            )
        )
    return out


def _constrained_linear_fit(measurements: Sequence[Measurement]) -> tuple[float, float]:
    """Least squares in fixed+rate, constrained to every [min,max] band.

    For each candidate rate the fixed term is the feasible interval's
    least-squares optimum (clamped), so the returned line always reproduces
    each measured median inside that cell's measured min/max band.
    """
    lower = max(m.min_ticks - 0.0 * m.size_bytes for m in measurements)
    lo = 0.0
    hi = 0.5
    # Coarse-to-fine deterministic scan; pure stdlib and independent of numpy.
    best = None
    rate = lo
    while rate <= hi + 1e-12:
        lows = [m.min_ticks - rate * m.size_bytes for m in measurements]
        highs = [m.max_ticks - rate * m.size_bytes for m in measurements]
        f_lo = max(lows) + 1e-7
        f_hi = min(highs) - 1e-7
        if f_lo <= f_hi:
            optimum = sum(m.median_ticks - rate * m.size_bytes for m in measurements) / len(
                measurements
            )
            fixed = min(max(optimum, f_lo), f_hi)
            sse = sum(
                (m.median_ticks - (fixed + rate * m.size_bytes)) ** 2
                for m in measurements
            )
            if best is None or sse < best[0]:
                best = (sse, fixed, rate)
        rate += 0.0005
    if best is None:
        raise ImemPageError("no feasible linear fit inside measured bands")
    _, fixed, rate = best
    return fixed, rate


def _make_fit(mode: str, measurements: Iterable[Measurement]) -> ModeFit:
    ms = tuple(m for m in measurements if m.mode == mode)
    if not ms:
        raise ImemPageError(f"no measurements for mode {mode!r}")
    fixed, rate = _constrained_linear_fit(ms)
    residuals = tuple(
        (m.size_bytes, m.median_ticks, m.median_ticks - (fixed + rate * m.size_bytes))
        for m in ms
    )
    band_low = min(r[2] for r in residuals)
    band_high = max(r[2] for r in residuals)
    receipts = tuple(dict.fromkeys(m.receipt for m in ms))
    return ModeFit(
        mode=mode,
        fixed_ticks=fixed,
        ticks_per_byte=rate,
        residuals=residuals,
        band_low=band_low,
        band_high=band_high,
        receipts=receipts,
    )


class ImemPageModel:
    """Calibrated halted/running loader page cost plus competition penalties."""

    def __init__(self) -> None:
        page = _page_measurements()
        self.measurements = tuple(page) + tuple(_dma_measurements())
        self.halted: ModeFit = _make_fit("halted", page)
        self.running: ModeFit = _make_fit("running", self.measurements)
        pager = _pager_measurements()
        self.measurements = self.measurements + tuple(pager)
        self.pager: ModeFit = _make_fit("pager", pager)
        self.receipts = (PAGE_RECEIPT_REL, DMA_RECEIPT_REL, PAGER_RECEIPT_REL)
        self._competition = self._competition_points()

    def fit(self, mode: str) -> ModeFit:
        if mode == "halted":
            return self.halted
        if mode == "running":
            return self.running
        if mode == "pager":
            return self.pager
        raise ImemPageError(f"unknown mode {mode!r}")

    def measurements_for(self, mode: str) -> tuple[Measurement, ...]:
        return tuple(m for m in self.measurements if m.mode == mode)

    def _competition_points(self) -> dict[str, dict[int, float]]:
        data = _load_receipt(PAGE_RECEIPT)
        baseline = {
            int(c["size_bytes"]): float(c["median_ticks"])
            for c in data["pooled_cell_summaries"]
            if c["cell"] == "running_loader"
        }
        points: dict[str, dict[int, float]] = {"dmem": {}, "pi": {}}
        for cell in data["pooled_cell_summaries"]:
            name = cell["cell"]
            if name not in ("dmem_competition", "pi_competition"):
                continue
            kind = "dmem" if name.startswith("dmem") else "pi"
            size = int(cell["size_bytes"])
            base = baseline[size]
            penalty = float(cell["median_ticks"]) - base
            points[kind][size] = max(0.0, penalty)
        return points

    def _penalty(self, kind: str, size_bytes: int) -> tuple[float, str]:
        pts = self._competition[kind]
        lo, hi = min(pts), max(pts)
        bytes_ = round_up_8(size_bytes)
        if bytes_ <= lo:
            ticks = pts[lo]
            label = (
                f"SIM clamped at {lo} B from MEASURED-PHYS {kind} competition cells"
            )
        elif bytes_ >= hi:
            ticks = pts[hi]
            label = (
                f"SIM clamped at {hi} B from MEASURED-PHYS {kind} competition cells"
            )
        else:
            ticks = pts[lo] + (pts[hi] - pts[lo]) * (bytes_ - lo) / (hi - lo)
            label = (
                f"SIM interpolated between {lo} and {hi} B from MEASURED-PHYS "
                f"{kind} competition cells"
            )
        return ticks, label

    def load_cost(
        self,
        size_bytes: int,
        mode: str = "running",
        concurrent_dmem_dma: bool = False,
        concurrent_pi: bool = False,
    ) -> PageCost:
        fit = self.fit(mode)
        padded = round_up_8(size_bytes)
        base = fit.predict_ticks(padded)
        low, high = fit.interval_ticks(padded)
        dmem_pen = 0.0
        dmem_label = "SIM none"
        pi_pen = 0.0
        pi_label = "SIM none"
        if mode == "pager" and (concurrent_dmem_dma or concurrent_pi):
            raise ImemPageError("pager mode has no measured competition penalty")
        if concurrent_dmem_dma:
            dmem_pen, dmem_label = self._penalty("dmem", padded)
        if concurrent_pi:
            pi_pen, pi_label = self._penalty("pi", padded)
        total = base + dmem_pen + pi_pen
        return PageCost(
            requested_bytes=size_bytes,
            padded_bytes=padded,
            mode=mode,
            base_ticks=base,
            dmem_penalty_ticks=dmem_pen,
            pi_penalty_ticks=pi_pen,
            total_ticks=total,
            low_ticks=low + dmem_pen + pi_pen,
            high_ticks=high + dmem_pen + pi_pen,
            dmem_label=dmem_label,
            pi_label=pi_label,
            evidence=EVIDENCE,
            receipts=(PAGER_RECEIPT_REL,) if mode == "pager" else (PAGE_RECEIPT_REL, DMA_RECEIPT_REL),
        )


_DEFAULT_MODEL: ImemPageModel | None = None


def default_model() -> ImemPageModel:
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = ImemPageModel()
    return _DEFAULT_MODEL


def validate_layout(
    layout: Sequence[Window], imem_bytes: int = IMEM_BYTES
) -> dict[str, Window]:
    by_name: dict[str, Window] = {}
    ordered = sorted(layout, key=lambda w: (w.start_bytes, w.size_bytes, w.name))
    previous_end = 0
    for win in ordered:
        if win.name in by_name:
            raise ImemPageError(f"duplicate window name {win.name!r}")
        if win.start_bytes < 0 or win.size_bytes <= 0:
            raise ImemPageError(f"bad window extent {win.name!r}")
        if win.start_bytes < previous_end:
            raise ImemPageError(f"overlapping windows at {win.name!r}")
        if win.start_bytes + win.size_bytes > imem_bytes:
            raise ImemPageError(f"window {win.name!r} exceeds IMEM")
        by_name[win.name] = win
        previous_end = win.start_bytes + win.size_bytes
    return by_name


def predict_exposed_stall(
    segments: Mapping[str, int] | Sequence[Segment],
    layout: Sequence[Window],
    schedule: Sequence[PageLoad],
    model: ImemPageModel | None = None,
    imem_bytes: int = IMEM_BYTES,
) -> ScheduleResult:
    """Predict exposed paging stall per token.

    A load issued ahead may overlap prior RSP compute: exposed =
    max(0, load cost - overlappable compute window). An on-demand load has no
    compute window and is fully exposed. Sizes over their window, overlapping
    windows, and loads into the executing window are rejected.
    """
    model = model or default_model()
    sizes = (
        {s.name: round_up_8(s.size_bytes) for s in segments}
        if not isinstance(segments, Mapping)
        else {k: round_up_8(v) for k, v in segments.items()}
    )
    windows = validate_layout(layout, imem_bytes)
    results: list[LoadResult] = []
    for load in schedule:
        if load.segment not in sizes:
            raise ImemPageError(f"unknown segment {load.segment!r}")
        if load.window not in windows:
            raise ImemPageError(f"unknown window {load.window!r}")
        win = windows[load.window]
        if win.executing:
            raise ImemPageError(f"load into executing window {load.window!r}")
        if sizes[load.segment] > win.size_bytes:
            raise ImemPageError(
                f"segment {load.segment!r} ({sizes[load.segment]} B) exceeds "
                f"window {load.window!r} ({win.size_bytes} B)"
            )
        cost = model.load_cost(
            sizes[load.segment],
            mode=load.mode,
            concurrent_dmem_dma=load.concurrent_dmem_dma,
            concurrent_pi=load.concurrent_pi,
        )
        overlap = max(0.0, load.overlap_ticks) if load.issued_ahead else 0.0
        exposed = max(0.0, cost.total_ticks - overlap)
        results.append(
            LoadResult(
                segment=load.segment,
                window=load.window,
                issued_ahead=load.issued_ahead,
                cost=cost,
                exposed_ticks=exposed,
            )
        )
    total = sum(r.exposed_ticks for r in results)
    return ScheduleResult(
        loads=tuple(results),
        exposed_ticks=total,
        evidence=EVIDENCE,
        receipts=(PAGE_RECEIPT_REL, DMA_RECEIPT_REL),
    )


def code_size_net(
    resident_compute_ticks: float,
    paged_compute_ticks: float,
    segment_sizes: Sequence[int],
    calls_per_token: float,
    mode: str = "running",
    overlap_ticks: float = 0.0,
    model: ImemPageModel | None = None,
) -> NetResult:
    """Net ms/token and break-even calls for a bigger, faster paged variant.

    Paging is charged once per token; compute savings scale with calls/token.
    A negative net means the resident variant still wins.
    """
    model = model or default_model()
    if calls_per_token <= 0:
        raise ImemPageError("calls_per_token must be positive")
    paging = sum(model.load_cost(sz, mode=mode).total_ticks for sz in segment_sizes)
    exposed = max(0.0, paging - max(0.0, overlap_ticks))
    saved_per_call = resident_compute_ticks - paged_compute_ticks
    net_ticks = calls_per_token * saved_per_call - exposed
    if saved_per_call > 0:
        break_even = exposed / saved_per_call
    elif exposed == 0:
        break_even = 0.0
    else:
        break_even = float("inf")
    return NetResult(
        net_ms_per_token=net_ticks * TICK_MS,
        break_even_calls=break_even,
        paging_ms_per_token=exposed * TICK_MS,
        paging_ticks=exposed,
        savings_ticks_per_token=calls_per_token * saved_per_call,
        evidence=EVIDENCE,
        receipts=(PAGE_RECEIPT_REL, DMA_RECEIPT_REL),
    )


__all__ = [
    "DMA_RECEIPT",
    "DMA_RECEIPT_REL",
    "EVIDENCE",
    "IMEM_BYTES",
    "ImemPageError",
    "ImemPageModel",
    "LoadResult",
    "Measurement",
    "ModeFit",
    "NetResult",
    "PAGE_RECEIPT",
    "PAGE_RECEIPT_REL",
    "PageCost",
    "PageLoad",
    "ROUND_BYTES",
    "ScheduleResult",
    "Segment",
    "TICK_HZ",
    "TICK_MS",
    "Window",
    "code_size_net",
    "default_model",
    "predict_exposed_stall",
    "round_up_8",
    "validate_layout",
]
