"""Parse and validate the buffered Neural Life stage-trace dump.

The instrumented V31 ROM (`LIFE_STAGE_TRACE=1`, `V31_STAGE_TRACE=1` build)
buffers t0..t4 of `cpu_art_loop` for 64 display iterations and, after the
window, prints paced lines over USB:

    PAD,0 .. PAD,7
    STG_META,ticks_hz=46875000,frames=64,bands=10,first_frame=9
    STG,<frame>,<stage>,<start>,<end>        (256 lines)
    S,frames=64,mean_ms=...,mean_macro_ms=...
    STATUS,OK,frames=64,stg_lines=256
    SAVE_DMA_COMPLETE,DONE

This module is Neural Life specific. It does not model or predict hardware;
it only validates and summarizes MEASURED-PHYS-USB CP0 Count ticks.

Run directly:
    python3 experiments/neural_life/life_stage_trace.py guest_usb.log
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from pathlib import Path
from statistics import median
from typing import Iterable

TICKS_HZ = 46_875_000
STAGES = ("macro", "fine", "texture", "paint")
_EXPECTED_STAGES = frozenset(STAGES)

_META = re.compile(
    r"^STG_META,ticks_hz=(\d+),frames=(\d+),bands=(\d+),first_frame=(\d+)$"
)
_STG = re.compile(
    r"^STG,(\d+),(macro|fine|texture|paint),(\d+),(\d+)$"
)
_SUMMARY = re.compile(
    r"^S,frames=(\d+),mean_ms=(\d+)\.(\d+),"
    r"mean_macro_ms=(\d+)\.(\d+),mean_fine_ms=(\d+)\.(\d+),"
    r"mean_texture_ms=(\d+)\.(\d+),mean_paint_ms=(\d+)\.(\d+)$"
)
_STATUS = re.compile(r"^STATUS,OK,frames=(\d+),stg_lines=(\d+)$")
_PAD = re.compile(r"^PAD,(\d+)$")


class StageTraceError(ValueError):
    """Malformed or incomplete stage-trace dump."""


@dataclass(frozen=True)
class StageTrace:
    ticks_hz: int
    frames: int
    bands: int
    first_frame: int
    # frame -> stage -> (start, end)
    records: dict[int, dict[str, tuple[int, int]]]
    pads: tuple[int, ...] = ()
    summary: dict[str, float] | None = None
    status: tuple[int, int] | None = None
    save_complete: bool = False

    def duration_ticks(self, frame: int, stage: str) -> int:
        start, end = self.records[frame][stage]
        return end - start

    def frame_total_ticks(self, frame: int) -> int:
        return (self.records[frame]["paint"][1] -
                self.records[frame]["macro"][0])

    def _ms(self, ticks: float) -> float:
        return ticks * 1000.0 / self.ticks_hz

    def stage_durations(self) -> dict[str, list[int]]:
        out = {stage: [] for stage in STAGES}
        for frame in sorted(self.records):
            for stage in STAGES:
                out[stage].append(self.duration_ticks(frame, stage))
        return out

    def summary_stats(self) -> dict:
        durations = self.stage_durations()
        stages = {}
        for stage in STAGES:
            values = durations[stage]
            stages[stage] = {
                "median_ms": self._ms(median(values)),
                "mean_ms": self._ms(sum(values) / len(values)),
                "min_ms": self._ms(min(values)),
                "max_ms": self._ms(max(values)),
                "median_ticks": median(values),
            }
        totals = [self.frame_total_ticks(f) for f in sorted(self.records)]
        return {
            "evidence": "MEASURED-PHYS-USB",
            "ticks_hz": self.ticks_hz,
            "frames": self.frames,
            "bands": self.bands,
            "first_frame": self.first_frame,
            "stages": stages,
            "frame_total_median_ms": self._ms(median(totals)),
            "frame_total_mean_ms": self._ms(sum(totals) / len(totals)),
        }

    def band_stats(self) -> dict[int, dict[str, float]]:
        """Median stage duration (ms) for each band index (frame-1)%bands."""
        out: dict[int, dict[str, float]] = {}
        for band in range(self.bands):
            frames = [f for f in sorted(self.records)
                      if (f - 1) % self.bands == band]
            if not frames:
                continue
            out[band] = {
                stage: self._ms(median(self.duration_ticks(f, stage)
                                       for f in frames))
                for stage in STAGES
            }
        return out


def parse_log(text: str) -> StageTrace:
    """Extract the stage trace from a raw USB log.

    Unrelated log lines are ignored. Missing or inconsistent trace lines
    raise StageTraceError.
    """
    meta: tuple[int, int, int, int] | None = None
    records: dict[int, dict[str, tuple[int, int]]] = {}
    pads: list[int] = []
    summary: dict[str, float] | None = None
    status: tuple[int, int] | None = None
    save_complete = False

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("\ufeff"):
            line = line.lstrip("\ufeff")
        if not line:
            continue
        m = _META.match(line)
        if m:
            if meta is not None:
                raise StageTraceError("duplicate STG_META")
            hz, frames, bands, first = (int(x) for x in m.groups())
            if hz != TICKS_HZ:
                raise StageTraceError(f"unexpected ticks_hz={hz}")
            if frames <= 0 or bands <= 0 or first <= 0:
                raise StageTraceError("nonpositive STG_META field")
            meta = (hz, frames, bands, first)
            continue
        m = _STG.match(line)
        if m:
            frame, stage, start, end = (int(m.group(1)), m.group(2),
                                        int(m.group(3)), int(m.group(4)))
            if start >= end:
                raise StageTraceError(
                    f"non-increasing STG span frame={frame} stage={stage}")
            per = records.setdefault(frame, {})
            if stage in per:
                raise StageTraceError(
                    f"duplicate STG frame={frame} stage={stage}")
            per[stage] = (start, end)
            continue
        m = _PAD.match(line)
        if m:
            pads.append(int(m.group(1)))
            continue
        m = _SUMMARY.match(line)
        if m:
            g = m.groups()
            summary = {
                "frames": int(g[0]),
                "mean_ms": float(f"{g[1]}.{g[2]}"),
                "mean_macro_ms": float(f"{g[3]}.{g[4]}"),
                "mean_fine_ms": float(f"{g[5]}.{g[6]}"),
                "mean_texture_ms": float(f"{g[7]}.{g[8]}"),
                "mean_paint_ms": float(f"{g[9]}.{g[10]}"),
            }
            continue
        m = _STATUS.match(line)
        if m:
            status = (int(m.group(1)), int(m.group(2)))
            continue
        if line == "SAVE_DMA_COMPLETE,DONE":
            save_complete = True
            continue

    if meta is None:
        raise StageTraceError("missing STG_META")
    hz, frames, bands, first = meta
    expected_frames = list(range(first, first + frames))
    if sorted(records) != expected_frames:
        missing = sorted(set(expected_frames) - set(records))
        extra = sorted(set(records) - set(expected_frames))
        raise StageTraceError(
            f"frame set mismatch missing={missing[:4]} extra={extra[:4]}")
    for frame in expected_frames:
        per = records[frame]
        if set(per) != _EXPECTED_STAGES:
            raise StageTraceError(
                f"frame {frame} stages={sorted(per)}")
        prev_end = None
        for stage in STAGES:
            start, end = per[stage]
            if prev_end is not None and start != prev_end:
                raise StageTraceError(
                    f"non-contiguous stage boundary frame={frame} "
                    f"stage={stage} start={start} prev_end={prev_end}")
            prev_end = end
        # Frames must advance strictly (t4 of one before t0 of next).
        later = [f for f in expected_frames if f > frame]
        if later:
            if records[later[0]]["macro"][0] <= per["paint"][1]:
                raise StageTraceError(
                    f"overlapping frames {frame} and {later[0]}")
    if summary is not None:
        if summary["frames"] != frames:
            raise StageTraceError("summary frame count mismatch")
        if any(summary[k] < 0 for k in summary if k != "frames"):
            raise StageTraceError("negative summary mean")
    if status is not None and status != (frames, frames * len(STAGES)):
        raise StageTraceError(f"unexpected STATUS fields {status}")
    return StageTrace(
        ticks_hz=hz,
        frames=frames,
        bands=bands,
        first_frame=first,
        records=records,
        pads=tuple(pads),
        summary=summary,
        status=status,
        save_complete=save_complete,
    )


def load_log(path: str | Path) -> StageTrace:
    return parse_log(Path(path).read_text(errors="replace"))


def main(argv: Iterable[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", help="guest_usb.log from an instrumented run")
    ap.add_argument("--json", help="write summary JSON to this path")
    args = ap.parse_args(argv)
    trace = load_log(args.log)
    stats = trace.summary_stats()
    stats["pads"] = list(trace.pads)
    stats["save_complete"] = trace.save_complete
    stats["bands"] = trace.bands
    stats["band_medians_ms"] = {
        str(k): v for k, v in trace.band_stats().items()
    }
    text = json.dumps(stats, indent=2)
    if args.json:
        Path(args.json).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
