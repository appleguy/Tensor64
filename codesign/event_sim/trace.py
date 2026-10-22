"""x5v6 trace parsing and operation graph. Raw physical timestamps are immutable."""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

TICKS_HZ = 46_875_000

# Decoded from benchmarks/n64/heldout_x5_v6/x5v6_trace.h.
PAIR = {
    "PI_ISSUE": ("PI_COMPLETE", "pi"),
    "ISR_ENTER": ("ISR_EXIT", "isr"),
    "SD_READ_BEG": ("SD_READ_END", "sd"),
    "SD_ASYNC_ISSUE": ("SD_ASYNC_READY", "sd_async"),
    "RSP_WAIT_BEG": ("RSP_WAIT_END", "rsp_wait"),
    "STAGE_BEG": ("STAGE_END", "cpu_stage"),
    "FENCE_BEG": ("FENCE_END", "fence"),
    "CACHE_BEG": ("CACHE_END", "cache"),
    "PASS_BEG": ("PASS_END", "pass"),
    "SD_PI_WAIT_BEG": ("SD_PI_WAIT_END", "sd_pi_wait"),
    "ENGRAM_BEG": ("ENGRAM_END", "engram"),
    "SD_JOB_BEG": ("SD_JOB_END", "sd_job"),
    "TOKEN_BEG": ("TOKEN_END", "token"),
    "BRAM_COPY_BEG": ("BRAM_COPY_END", "bram_copy"),
}
ENDS = {end: start for start, (end, _) in PAIR.items()}
VALID_EVENTS = set(PAIR) | set(ENDS) | {
    "RSP_SUBMIT", "SLOT", "SD_DEADLINE_HIT", "NONE",
}

class TraceError(ValueError):
    """Invalid or ambiguous trace structure."""


@dataclass(frozen=True)
class Record:
    tick: int
    source: str
    kind: str
    arg: int
    detail: str
    ordinal: int


@dataclass(frozen=True)
class Operation:
    ident: str
    kind: str
    resource: str
    start: int
    end: int
    arg: int
    begin_ordinal: int
    end_ordinal: int
    token: int | None
    dependencies: tuple[str, ...] = ()

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass
class TraceGraph:
    source: str
    records: list[Record]
    operations: list[Operation]
    slot_transitions: list[dict]
    ambiguities: list[str] = field(default_factory=list)

    @property
    def token_ops(self) -> list[Operation]:
        return [op for op in self.operations if op.kind == "token"]

    def steady_ticks(self) -> float:
        """Scoring metric: mean TOKEN_BEG periods 1->2 and 2->3."""
        starts = [op.start for op in self.token_ops]
        if len(starts) < 4:
            raise TraceError("steady score requires four token boundaries")
        return ((starts[2] - starts[1]) + (starts[3] - starts[2])) / 2


def parse_csv(path: str | Path) -> list[Record]:
    """Keep CSV merge order for equal ticks; reject counter inversions."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["t_ticks", "engine_src", "type", "arg", "detail"]:
            raise TraceError(f"unexpected CSV columns: {reader.fieldnames}")
        out = []
        last = -1
        for i, row in enumerate(reader):
            try:
                tick, arg = int(row["t_ticks"]), int(row["arg"], 0)
            except (ValueError, TypeError) as exc:
                raise TraceError(f"invalid integer at row {i+2}") from exc
            source, kind = row["engine_src"], row["type"]
            if tick < last or tick < 0:
                raise TraceError(f"non-monotone CP0 ticks at CSV row {i+2}")
            if source not in ("main", "isr") or kind not in VALID_EVENTS:
                raise TraceError(f"unknown event/source at CSV row {i+2}: {kind}/{source}")
            if not 0 <= arg <= 65535:
                raise TraceError(f"16-bit arg out of range at CSV row {i+2}")
            out.append(Record(tick, source, kind, arg, row["detail"], i))
            last = tick
    return out


def operation_graph(records: list[Record], source: str = "<records>") -> TraceGraph:
    """Pair intervals exactly by kind/arg, preserving nesting and occurrence IDs.

    The graph records trace-derived ordering; it does NOT infer an unseen RSP
    completion or untraced CPU compute from RSP_WAIT_END. Replaying original
    timestamp gaps is a self-consistency diagnostic, not held-out validation.
    """
    pending: dict[tuple[str, int], list[Record]] = defaultdict(list)
    operations: list[Operation] = []
    ambiguities: list[str] = []
    slots: list[dict] = []
    active_token: int | None = None
    active_pi: set[int] = set()
    previous_by_lane: dict[str, Operation] = {}
    submit: dict[int, list[Record]] = defaultdict(list)
    slot_state: dict[int, tuple[int, int]] = {}
    for rec in records:
        if rec.kind == "TOKEN_BEG":
            active_token = rec.arg
        if rec.kind == "RSP_SUBMIT":
            submit[rec.arg].append(rec)
        if rec.kind in PAIR:
            pending[(rec.kind, rec.arg)].append(rec)
            if rec.kind == "PI_ISSUE":
                if active_pi:
                    raise TraceError(f"second PI DMA in flight at tick {rec.tick}")
                active_pi.add(rec.arg)
        if rec.kind in ENDS:
            start_kind = ENDS[rec.kind]
            stack = pending[(start_kind, rec.arg)]
            if not stack:
                raise TraceError(f"unpaired {rec.kind}:{rec.arg} at {rec.tick}")
            begin = stack.pop()
            if rec.tick < begin.tick:
                raise TraceError("negative interval")
            if rec.kind == "PI_COMPLETE":
                if rec.arg not in active_pi:
                    raise TraceError("PI completion without issue")
                active_pi.remove(rec.arg)
            resource = PAIR[start_kind][1]
            ident = f"{resource}:{begin.ordinal}"
            deps: list[str] = []
            # Only disjoint same-lane intervals imply sequential serialization.
            prev = previous_by_lane.get(resource)
            if prev is not None and prev.end <= begin.tick:
                deps.append(prev.ident)
            op = Operation(ident, resource, resource, begin.tick, rec.tick,
                           rec.arg, begin.ordinal, rec.ordinal, active_token,
                           tuple(deps))
            operations.append(op)
            if prev is None or prev.end <= begin.tick:
                previous_by_lane[resource] = op
            if rec.kind == "RSP_WAIT_END" and submit[rec.arg]:
                begun = submit[rec.arg].pop(0)
                operations.append(Operation(f"rsp_submit_wait:{begun.ordinal}",
                    "rsp_submit_wait_bound", "rsp", begun.tick, rec.tick,
                    rec.arg, begun.ordinal, rec.ordinal, active_token))
            if rec.kind == "TOKEN_END":
                active_token = None
        if rec.kind == "SLOT":
            state = (rec.arg >> 12) & 0xF
            slot = (rec.arg >> 10) & 3
            k_low = rec.arg & 1023
            if slot >= 3 or state not in (1, 2, 3):
                raise TraceError(f"malformed slot event at {rec.tick}")
            previous = slot_state.get(slot)
            if state == 1:
                if previous and previous[1] == 1:
                    raise TraceError(f"slot {slot} overwritten while loading")
                # A READY slot may be reused after consumption, not observable.
            else:
                if previous is None:
                    # Warm-up may preload a slot outside the timed window.
                    # Do not infer its unobserved earlier state.
                    ambiguities.append(
                        f"slot {slot}: initial state {state} for low10={k_low} "
                        "without in-window LOADING"
                    )
                elif previous[0] != k_low or previous[1] != state - 1:
                    raise TraceError(f"slot {slot} illegal transition {previous} -> {(k_low,state)}")
            slot_state[slot] = (k_low, state)
            slots.append({"tick": rec.tick, "slot": slot, "state": state,
                          "k_low10": k_low, "ordinal": rec.ordinal})
    missing = [(k, len(v)) for k, v in pending.items() if v]
    if missing:
        raise TraceError(f"unpaired beginnings: {missing[:6]}")
    if active_pi:
        raise TraceError(f"incomplete PI DMA: {active_pi}")
    if any(submit.values()):
        raise TraceError("RSP submission without corresponding wait completion")
    # Pair validity doesn't establish RSP actual start/end; the wait is a CPU
    # blocked interval. PI_COMPLETE is completion observation, not necessarily
    # raw controller idle timestamp.
    ambiguities.extend([
        "RSP_SUBMIT to RSP_WAIT_END is an upper-bound proxy; no RSP idle timestamp",
        "PI_COMPLETE marks CPU/ISR observation, not necessarily hardware DMA stop",
        "EV_SLOT carries only low 10 load-id bits; full ID from PI issue/complete",
        "Cross-writer equal-tick total order follows host CSV, not guest atomic order",
    ])
    operations.sort(key=lambda x: (x.start, x.begin_ordinal, x.end_ordinal))
    return TraceGraph(source, records, operations, slots, ambiguities)


def load_trace(path: str | Path) -> TraceGraph:
    return operation_graph(parse_csv(path), str(path))
