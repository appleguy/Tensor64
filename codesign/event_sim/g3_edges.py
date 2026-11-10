"""Strict ingestion of pass-28 T64EDGE text, not a hardware-busy profiler.

Provenance is supplied by the operator and bound to the complete log by SHA256;
the serializer itself does not encode ROM, token, run ID or physical origin.
The capture is one bounded token, not the 128-token aggregate. COUNT values
cover that capture but NO_ISSUE is coalesced, and newer builds omit cache
edges; serializer selects which omission is allowed. A zero loss counter alone
does not prove absence of instrumentation bugs. Counts and matching spans are
therefore checked as well, and incomplete boundary-crossing spans are rejected.
CP0 Count is modulo 2**32; the entire capture must be shorter than 2**31 ticks.
Equal-tick merge order across producers is not a causal ordering guarantee.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Mapping, Sequence

HZ = 46_875_000
LIMIT = 1 << 31
UINT32 = 1 << 32
# Source x5v6_trace.h / x5v6_chain.h, CPU-observed walls only.
PAIRS = {1:(2,'logical_load_issue_to_finalize'), 3:(4,'irq_observed'), 5:(6,'sd_read_wall'),
         10:(11,'rspq_wait_wall'), 12:(13,'stage_wall'),
         14:(15,'load_fence_wall'), 16:(17,'cache_wall'),
         19:(20,'pass_wall'), 21:(22,'sd_pi_wait_wall'),
         23:(24,'engram_wall'), 25:(26,'sd_job_wall'),
         28:(29,'token_wall'), 30:(31,'bram_copy_wall'),
         39:(40,'ffn_cpu_wall'), 65:(67,'shared_issue_to_idle_observed'),
         66:(68,'expert_issue_to_idle_observed')}
ENDS = {end: (start, name) for start, (end, name) in PAIRS.items()}


class TraceError(ValueError):
    pass


@dataclass(frozen=True)
class Provenance:
    run_id: str
    rom_sha256: str
    trace_sha256: str
    token: int
    mode: str  # timer ON/OFF in the same ROM
    origin: str  # 'physical' or 'fixture'; physical is operator-attested
    serializer: str  # 'edge-v1' or 'edge-v1-cache-filtered'


@dataclass(frozen=True)
class Interval:
    name: str
    ident: int
    begin_tick: int  # relative to first captured edge
    end_tick: int

    @property
    def milliseconds(self) -> float:
        return (self.end_tick - self.begin_tick) * 1000 / HZ


@dataclass(frozen=True)
class Capture:
    provenance: Provenance
    intervals: tuple[Interval, ...]
    event_count: int
    duration_ticks: int
    measured_ms_per_token: float | None
    raw: bytes  # retained so the validation gate can recheck integrity

    def summarize(self) -> dict[str, dict[str, float | int]]:
        """Per-class inclusive observed intervals; may overlap, never busy fractions."""
        result: dict[str, dict[str, float | int]] = {}
        for span in self.intervals:
            row = result.setdefault(span.name, {'count': 0, 'total_ms': 0.0})
            row['count'] += 1
            row['total_ms'] += span.milliseconds
        return result


def _fields(line: str, tag: str, keys: set[str]) -> dict[str, int]:
    parts = line.split(',')
    if parts[:2] != ['T64EDGE', tag]:
        raise TraceError('unexpected record')
    out = {}
    for part in parts[2:]:
        k, sep, v = part.partition('=')
        if not sep or k in out or not re.fullmatch(r'\d+', v):
            raise TraceError(f'malformed {tag}')
        out[k] = int(v)
    if set(out) != keys:
        raise TraceError(f'wrong {tag} fields')
    return out


def _provenance(p: Provenance, data: bytes) -> None:
    if not isinstance(p, Provenance) or not isinstance(p.run_id, str) or not p.run_id.strip():
        raise TraceError('missing run provenance')
    if not isinstance(p.rom_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', p.rom_sha256):
        raise TraceError('missing ROM SHA256')
    if not isinstance(p.trace_sha256, str) or p.trace_sha256 != hashlib.sha256(data).hexdigest():
        raise TraceError('trace SHA256 mismatch')
    # This serializer is enabled only for pos == 127 in the builder.
    if type(p.token) is not int or p.token != 127:
        raise TraceError('unexpected capture token')
    if p.mode not in ('OFF', 'ON') or p.origin not in ('physical', 'fixture'):
        raise TraceError('missing mode/origin')
    if p.serializer not in ('edge-v1', 'edge-v1-cache-filtered'):
        raise TraceError('unknown serializer')


def ingest(data: bytes, provenance: Provenance) -> Capture:
    _provenance(provenance, data)
    try:
        lines = data.decode('utf-8').splitlines()
    except UnicodeError as exc:
        raise TraceError('invalid log encoding') from exc
    meta = None
    config = None
    summary = None
    counts: dict[tuple[int, int], int] = {}
    events = []
    for line in lines:
        if line.startswith('T64BENCH,G3_PROFILE_TOTAL,'):
            if summary is not None: raise TraceError('duplicate profile total')
            summary = _fields(line.replace('T64BENCH,G3_PROFILE_TOTAL,', 'T64EDGE,SUMMARY,', 1),
                              'SUMMARY', {'tokens','total_ticks','sd_ticks','engram_ticks','model_ticks'})
            if summary['tokens'] != 128 or summary['total_ticks'] <= 0:
                raise TraceError('invalid profile total')
            continue
        if not line.startswith('T64EDGE,'):
            continue
        tag = line.split(',', 2)[1]
        if tag == 'META':
            if meta is not None: raise TraceError('duplicate META')
            meta = _fields(line, tag, {'timer', 'main', 'irq', 'lost_main', 'lost_irq'})
        elif tag == 'CONFIG':
            if config is not None: raise TraceError('duplicate CONFIG')
            config = _fields(line, tag, {'capture', 'timer'})
        elif tag == 'COUNT':
            f = _fields(line, tag, {'src', 'event', 'count'})
            k = (f['src'], f['event'])
            if k in counts or f['src'] not in (0, 1) or not 0 <= f['event'] < 128 or not 0 < f['count'] < UINT32-1:
                raise TraceError('invalid COUNT')
            counts[k] = f['count']
        elif tag == 'EVENT':
            f = _fields(line, tag, {'tick', 'event', 'id', 'detail', 'irq'})
            if not (0 <= f['tick'] < UINT32 and 0 <= f['event'] < 128
                    and 0 <= f['id'] < 65536 and 0 <= f['detail'] < 256 and f['irq'] in (0, 1)):
                raise TraceError('invalid EVENT')
            events.append(f)
        else:
            raise TraceError(f'unknown T64EDGE record {tag}')
    if meta is None or not events or meta['lost_main'] or meta['lost_irq']:
        raise TraceError('missing or lossy capture')
    if meta['timer'] != (provenance.mode == 'ON'):
        raise TraceError('mode mismatch')
    if config is not None and (config['capture'] != 1 or config['timer'] != meta['timer']):
        raise TraceError('capture disabled or configuration mismatch')
    seen = Counter((e['irq'], e['event']) for e in events)
    if sum(not e['irq'] for e in events) != meta['main'] or sum(e['irq'] for e in events) != meta['irq']:
        raise TraceError('truncated or mismatched producer stream')
    filtered = {69} | ({16, 17} if provenance.serializer == 'edge-v1-cache-filtered' else set())
    for key in set(counts) | set(seen):
        if (seen[key] > counts.get(key, 0) if key[1] in filtered else seen[key] != counts.get(key, 0)):
            raise TraceError('COUNT/event mismatch')
    if provenance.serializer == 'edge-v1-cache-filtered' and any(e['event'] in (16,17) for e in events):
        raise TraceError('filtered cache event present')
    origin = events[0]['tick']
    last = 0
    opened: dict[tuple[int, int], int] = {}
    intervals = []
    for e in events:
        tick = (e['tick'] - origin) % UINT32
        if tick >= LIMIT or tick < last:
            raise TraceError('ambiguous wrap or non-monotone timestamps')
        last = tick
        kind, ident = e['event'], e['id']
        if kind in PAIRS:
            key = (kind, ident)
            if key in opened: raise TraceError('duplicate span begin')
            opened[key] = tick
        elif kind in ENDS:
            begin, name = ENDS[kind]
            key = (begin, ident)
            if key not in opened: raise TraceError('unmatched span end')
            intervals.append(Interval(name, ident, opened.pop(key), tick))
    if opened: raise TraceError('unmatched span begin')
    if not intervals: raise TraceError('no complete measurable span')
    measured = (summary['total_ticks'] * 1000 / (summary['tokens'] * HZ)
                if summary is not None else None)
    return Capture(provenance, tuple(intervals), len(events), last, measured, data)


@dataclass(frozen=True)
class Heldout:
    capture: Capture
    predicted_ms: float
    measured_ms: float


def validation_gate(calibration: Sequence[Capture], heldouts: Sequence[Heldout]) -> str:
    """Fail closed; attested physical runs, disjoint IDs/logs, >=3 all <=3%."""
    if not calibration or len(heldouts) < 3:
        raise TraceError('need calibration and at least three held-out physical runs')
    captures = list(calibration) + [h.capture for h in heldouts]
    if any(not isinstance(c, Capture) or c.provenance.origin != 'physical' or not c.intervals for c in captures):
        raise TraceError('physical complete traces required')
    for capture in captures:
        if ingest(capture.raw, capture.provenance) != capture:
            raise TraceError('capture differs from ingested evidence')
    ids = [c.provenance.run_id for c in captures]
    hashes = [c.provenance.trace_sha256 for c in captures]
    if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
        raise TraceError('overlapping or duplicate run identity/trace')
    for h in heldouts:
        if h.capture.measured_ms_per_token is None or h.measured_ms != h.capture.measured_ms_per_token:
            raise TraceError('measurement must come from captured profile total')
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in (h.measured_ms, h.predicted_ms)):
            raise TraceError('missing or invalid measurement')
        if abs(h.predicted_ms - h.measured_ms) / h.measured_ms > .03:
            raise TraceError('held-out error exceeds 3%')
    return 'HELD-OUT-VALIDATED'
