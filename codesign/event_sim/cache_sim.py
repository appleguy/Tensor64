"""Address-based VR4300 D-cache occupancy model for the X5 FFN path.

This reports line fills, clean-victim misses, and dirty writebacks. It does not
convert them to cycles: miss/refill latency and interference from code, stack,
norm weights, and other live buffers are not calibrated by this model.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations


DCACHE_BYTES = 8 * 1024
DCACHE_LINE_BYTES = 16
DCACHE_SETS = DCACHE_BYTES // DCACHE_LINE_BYTES
DOT_BYTES = 64 * 1024
E_D = 512
E_VOCAB = 8192


@dataclass(frozen=True)
class BufferSpan:
    start: int
    size: int

    def line_addresses(self, line_bytes: int = DCACHE_LINE_BYTES):
        if self.size <= 0:
            return ()
        first = self.start & ~(line_bytes - 1)
        end = (self.start + self.size + line_bytes - 1) & ~(line_bytes - 1)
        return range(first, end, line_bytes)


@dataclass(frozen=True)
class AccessResult:
    hit: bool
    line_fills: int = 0
    clean_misses: int = 0
    dirty_evictions: int = 0
    dirty_victim_address: int | None = None


@dataclass
class CacheLine:
    tag: int
    dirty: bool


@dataclass
class _Counter:
    line_accesses: int = 0
    read_accesses: int = 0
    write_accesses: int = 0
    line_fills: int = 0
    clean_misses: int = 0
    dirty_evictions: int = 0
    explicit_writeback_lines: int = 0
    invalidated_lines: int = 0
    discarded_dirty_lines: int = 0

    def as_dict(self):
        return {
            "line_accesses": self.line_accesses,
            "read_accesses": self.read_accesses,
            "write_accesses": self.write_accesses,
            "line_fills": self.line_fills,
            "clean_misses": self.clean_misses,
            "dirty_evictions": self.dirty_evictions,
            "explicit_writeback_lines": self.explicit_writeback_lines,
            "invalidated_lines": self.invalidated_lines,
            "discarded_dirty_lines": self.discarded_dirty_lines,
        }


class DirectMappedCache:
    """Small deterministic tag/dirty simulator, indexed like the VR4300 D-cache."""

    def __init__(self, size_bytes: int = DCACHE_BYTES,
                 line_bytes: int = DCACHE_LINE_BYTES):
        if size_bytes <= 0 or line_bytes <= 0 or size_bytes % line_bytes:
            raise ValueError("cache size must be a positive multiple of line size")
        if line_bytes & (line_bytes - 1):
            raise ValueError("cache line size must be a power of two")
        sets = size_bytes // line_bytes
        if sets & (sets - 1):
            raise ValueError("direct-mapped cache set count must be a power of two")
        self.size_bytes = size_bytes
        self.line_bytes = line_bytes
        self.set_count = sets
        self._set_mask = sets - 1
        self._line_shift = line_bytes.bit_length() - 1
        self._tag_shift = self._line_shift + (sets.bit_length() - 1)
        self._lines: list[CacheLine | None] = [None] * sets

    def index(self, address: int) -> int:
        return (address >> self._line_shift) & self._set_mask

    def occupant(self, index: int) -> tuple[int, bool] | None:
        """Read one modeled set without changing its contents."""
        line = self._lines[index]
        if line is None:
            return None
        address = (line.tag * self.set_count + index) * self.line_bytes
        return address, line.dirty

    def access(self, address: int, write: bool = False) -> AccessResult:
        line_number = address >> self._line_shift
        index = line_number & self._set_mask
        tag = line_number >> (self._tag_shift - self._line_shift)
        current = self._lines[index]
        if current is not None and current.tag == tag:
            if write:
                current.dirty = True
            return AccessResult(hit=True)

        evicted_dirty = bool(current is not None and current.dirty)
        self._lines[index] = CacheLine(tag=tag, dirty=write)
        return AccessResult(
            hit=False,
            line_fills=1,
            clean_misses=0 if evicted_dirty else 1,
            dirty_evictions=1 if evicted_dirty else 0,
            dirty_victim_address=(current.tag * self.set_count + index) * self.line_bytes
            if evicted_dirty else None,
        )

    def writeback(self, start: int, size: int) -> int:
        """Apply Hit_Write_Back_D to a rounded range; return dirty resident lines."""
        cleaned = 0
        span = BufferSpan(start, size)
        for address in span.line_addresses(self.line_bytes):
            index = self.index(address)
            tag = address >> self._tag_shift
            line = self._lines[index]
            if line is not None and line.tag == tag and line.dirty:
                line.dirty = False
                cleaned += 1
        return cleaned

    def invalidate(self, start: int, size: int) -> tuple[int, int]:
        """Apply Hit_Invalidate_D; return (invalidated, dirty-discarded) counts."""
        invalidated = 0
        discarded_dirty = 0
        span = BufferSpan(start, size)
        for address in span.line_addresses(self.line_bytes):
            index = self.index(address)
            tag = address >> self._tag_shift
            line = self._lines[index]
            if line is not None and line.tag == tag:
                invalidated += 1
                discarded_dirty += int(line.dirty)
                self._lines[index] = None
        return invalidated, discarded_dirty


class _Stage:
    def __init__(self):
        self.total = _Counter()
        self.by_buffer: dict[str, _Counter] = {}

    def record(self, buffer: str, result: AccessResult, write: bool):
        counters = (self.total, self.by_buffer.setdefault(buffer, _Counter()))
        for counter in counters:
            counter.line_accesses += 1
            counter.write_accesses += int(write)
            counter.read_accesses += int(not write)
            counter.line_fills += result.line_fills
            counter.clean_misses += result.clean_misses
            counter.dirty_evictions += result.dirty_evictions

    def record_writeback(self, buffer: str, count: int):
        counters = (self.total, self.by_buffer.setdefault(buffer, _Counter()))
        for counter in counters:
            counter.explicit_writeback_lines += count

    def record_invalidate(self, buffer: str, invalidated: int, discarded_dirty: int):
        counters = (self.total, self.by_buffer.setdefault(buffer, _Counter()))
        for counter in counters:
            counter.invalidated_lines += invalidated
            counter.discarded_dirty_lines += discarded_dirty

    def as_dict(self):
        result = self.total.as_dict()
        result["by_buffer"] = {
            name: counters.as_dict() for name, counters in sorted(self.by_buffer.items())
        }
        return result


def _round_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def _validate_state_gap(state_gap_after_gate_bytes: int) -> None:
    if (not isinstance(state_gap_after_gate_bytes, int) or state_gap_after_gate_bytes < 0
            or state_gap_after_gate_bytes > 65_536 or state_gap_after_gate_bytes % 64):
        raise ValueError("state gap after gate must be a multiple of 64 in 0..65536")


def ffn_layout(width: int, state_base: int = 0,
               state_gap_after_gate_bytes: int = 0) -> dict[str, BufferSpan]:
    """Mirror e_state member order and an optional unused gap after ``gate``."""
    _validate_state_gap(state_gap_after_gate_bytes)
    if not isinstance(width, int) or width <= 0 or width % 64:
        raise ValueError("FFN width must be a positive multiple of 64")

    cursor = 0
    offsets: dict[str, int] = {}

    def member(name: str, size: int, align: int = 1):
        nonlocal cursor
        cursor = _round_up(cursor, align)
        offsets[name] = cursor
        cursor += size

    member("x", E_D * 4)
    member("n", E_D * 4)
    member("q", E_D * 4)
    member("k", 128 * 4)
    member("v", 128 * 4)
    member("a", E_D * 4)
    member("o", E_D * 4)
    member("gate", width * 4)
    offsets["state_gap_after_gate"] = cursor
    cursor += state_gap_after_gate_bytes
    member("up", width * 4)
    member("ff", width * 4)
    member("down", E_D * 4)
    member("logits", E_VOCAB * 4)
    member("q6", E_VOCAB * 4)
    member("qcodes", 8 * 64 * 2, 16)
    member("wcodes", 8 * 128 * 2, 16)
    member("qscale", 8 * 4)
    member("wscale", 8 * 4)
    member("kdots", 8 * 128 * 4)
    member("vdots", 8 * 64 * 4)
    quant_cols = max(width, E_D)
    member("quant_act", quant_cols * 2, 16)
    member("quant_sums", ((quant_cols + 63) // 64) * 4)
    member("quant_scale", 4)

    result = {
        name: BufferSpan(state_base + offsets[name], size)
        for name, size in (
            ("x", E_D * 4),
            ("n", E_D * 4),
            ("gate", width * 4),
            ("up", width * 4),
            ("ff", width * 4),
            ("down", E_D * 4),
            ("q6", E_VOCAB * 4),
            ("quant_act", quant_cols * 2),
            ("quant_sums", ((quant_cols + 63) // 64) * 4),
            ("quant_scale", 4),
        )
    }
    if state_gap_after_gate_bytes:
        result["state_gap_after_gate"] = BufferSpan(
            state_base + offsets["state_gap_after_gate"], state_gap_after_gate_bytes
        )
    return result


def _set_indices(span: BufferSpan, line_bytes: int, set_count: int):
    return frozenset((address // line_bytes) % set_count
                     for address in span.line_addresses(line_bytes))


def _pairwise_set_overlaps(layout: dict[str, BufferSpan]):
    names = ("gate", "up", "ff", "quant_act", "quant_sums", "q6", "raw_output")
    overlaps = {}
    sets = {
        name: _set_indices(layout[name], DCACHE_LINE_BYTES, DCACHE_SETS)
        for name in names if name in layout
    }
    for left, right in combinations(sets, 2):
        overlaps[f"{left}:{right}"] = len(sets[left] & sets[right])
    return overlaps


def simulate_ffn_stages(width: int, raw_start: int = 0,
                        state_gap_after_gate_bytes: int = 0) -> dict:
    """Simulate one FFN through a cold, state-local D-cache.

    ``raw_start`` is the unknown 64-byte-aligned color of the benchmark's
    separate 64 KiB RSP dot buffer, expressed relative to the e_state base.
    ``state_gap_after_gate_bytes`` models unused bytes after gate and before up.
    The routine models only active raw spans (F rows for gate/up; E_D for down).
    """
    _validate_state_gap(state_gap_after_gate_bytes)
    if raw_start < 0 or raw_start % DCACHE_LINE_BYTES:
        raise ValueError("raw output color must be nonnegative and 16-byte aligned")
    layout = ffn_layout(width, state_gap_after_gate_bytes=state_gap_after_gate_bytes)
    layout["raw_output"] = BufferSpan(raw_start, DOT_BYTES)
    cache = DirectMappedCache()
    stage_stats: dict[str, _Stage] = {}

    def stage(name):
        return stage_stats.setdefault(name, _Stage())

    def touch(name: str, address: int, write: bool, buffer: str):
        result = cache.access(address, write=write)
        stage(name).record(buffer, result, write)

    def span(name: str, key: str, size: int, write: bool):
        for address in BufferSpan(layout[key].start, size).line_addresses():
            touch(name, address, write, key)

    def small_op(name: str, key: str, byte_offset: int, size: int, write: bool):
        start = layout[key].start + byte_offset
        for address in BufferSpan(start, size).line_addresses():
            touch(name, address, write, key)

    def explicit_wb(name: str, key: str, size: int):
        count = cache.writeback(layout[key].start, size)
        stage(name).record_writeback(key, count)

    def invalidate_raw(name: str, rows: int):
        size = rows * 4
        invalidated, discarded = cache.invalidate(layout["raw_output"].start, size)
        stage(name).record_invalidate("raw_output", invalidated, discarded)

    def quantize(name: str, source_key: str, cols: int):
        # t64_quantize_act's max pass scans x, then its group loop reads four
        # floats and writes four int16 values before moving to the next group.
        span(name, source_key, cols * 4, write=False)
        small_op(name, "quant_scale", 0, 4, write=True)
        for i in range(0, cols, 4):
            small_op(name, source_key, i * 4, 16, write=False)
            small_op(name, "quant_act", i * 2, 8, write=True)
            if (i & 63) == 60 or i + 4 == cols:
                group = i // 64
                small_op(name, "quant_sums", group * 4, 4, write=True)

    def norm_quant_ffn():
        name = "norm_ffn"
        # t64_norm_quant: sum-of-squares pass, normalized-output pass, then
        # quantize the materialized n vector. Gamma lives in e_model and is
        # omitted because its runtime address is outside this state-local model.
        span(name, "x", E_D * 4, write=False)
        for i in range(0, E_D, 4):
            small_op(name, "x", i * 4, 16, write=False)
            small_op(name, "n", i * 4, 16, write=True)
        small_op(name, "quant_scale", 0, 4, write=True)
        for i in range(0, E_D, 4):
            small_op(name, "n", i * 4, 16, write=False)
            small_op(name, "quant_act", i * 2, 8, write=True)
            if (i & 63) == 60 or i + 4 == E_D:
                small_op(name, "quant_sums", (i // 64) * 4, 4, write=True)

    def gemv(name: str, rows: int, cols: int):
        # rsp_gemv writes back only the quant input range consumed by this
        # matrix. The RSP writes raw; the CPU invalidates raw and then
        # unpack_dots reads 16 halfwords and writes eight q6 values per tile.
        explicit_wb(name, "quant_act", cols * 2)
        explicit_wb(name, "quant_sums", ((cols + 63) // 64) * 4)
        invalidate_raw(name, rows)
        for row in range(0, rows, 8):
            raw_offset = (row // 8) * 32
            for address in BufferSpan(layout["raw_output"].start + raw_offset, 32).line_addresses():
                touch(name, address, write=False, buffer="raw_output")
            q6_start = layout["q6"].start + row * 4
            for address in BufferSpan(q6_start, 8 * 4).line_addresses():
                touch(name, address, write=True, buffer="q6")

    def epilogue(name: str, rows: int, output_key: str):
        # e2e_core's epilogue loads eight q6 rows then stores eight floats.
        for row in range(0, rows, 8):
            q6_start = layout["q6"].start + row * 4
            for address in BufferSpan(q6_start, 8 * 4).line_addresses():
                touch(name, address, write=False, buffer="q6")
            out_start = layout[output_key].start + row * 4
            for address in BufferSpan(out_start, 8 * 4).line_addresses():
                touch(name, address, write=True, buffer=output_key)

    norm_quant_ffn()
    gemv("gemv_gate", width, E_D)
    epilogue("epilogue_gate", width, "gate")
    gemv("gemv_up", width, E_D)
    epilogue("epilogue_up", width, "up")

    # t64_swiglu reads one 16-byte line from gate/up, then writes one ff line
    # for each four-element iteration. The order is significant for dead lines.
    for i in range(0, width, 4):
        for key in ("gate", "up"):
            address = layout[key].start + i * 4
            touch("activation", address, write=False, buffer=key)
        address = layout["ff"].start + i * 4
        touch("activation", address, write=True, buffer="ff")

    quantize("quantize_down", "ff", width)
    gemv("gemv_down", E_D, width)
    epilogue("epilogue_down", E_D, "down")

    # t64_vec_add processes four values at a time: load x, load down, store x.
    for i in range(0, E_D, 4):
        x_address = layout["x"].start + i * 4
        down_address = layout["down"].start + i * 4
        touch("residual_add", x_address, write=False, buffer="x")
        touch("residual_add", down_address, write=False, buffer="down")
        touch("residual_add", x_address, write=True, buffer="x")

    pair_layout = dict(layout)
    pair_layout["raw_output"] = BufferSpan(raw_start, width * 4)
    return {
        "width": width,
        "cache": {
            "kind": "VR4300 primary D-cache address model",
            "size_bytes": DCACHE_BYTES,
            "line_bytes": DCACHE_LINE_BYTES,
            "sets": DCACHE_SETS,
            "mapping": "direct-mapped, virtual index VA[12:4]",
            "write_policy": "write-back; store misses modeled as allocating",
        },
        "raw_start_relative_to_state": raw_start,
        "state_gap_after_gate_bytes": state_gap_after_gate_bytes,
        "set_overlaps": _pairwise_set_overlaps(pair_layout),
        "stages": {name: counters.as_dict() for name, counters in stage_stats.items()},
        "limits": [
            "cold empty cache at FFN entry; no preceding attention or earlier-layer state",
            "state-local arrays plus one color-selected RSP raw-output buffer only",
            "e_model norm weights, stack, trace/ISR state, code and allocator traffic omitted",
            "counts are simulated cache events, not physical miss counters or cycle predictions",
        ],
    }


def simulate_ffn_alignment_sweep(width: int, state_gap_after_gate_bytes: int = 0,
                                 *, state_base_mod64: int = 32) -> dict:
    """Sweep only raw-buffer colors allowed by the runtime alignment.

    The held-out X5 runner allocates ``guard_mem`` with ``memalign(64, ...)``
    and advances the payload by a 64-byte guard. Its raw-output pointer is
    therefore 64-byte aligned. The linked runner ELF places ``state`` at
    0x8004df20 (mod 64 = 32), so relative raw colors are 32 mod 64, not
    every 16-byte phase. Override ``state_base_mod64`` when profiling a ROM
    whose state symbol has a different low-six-bit address.
    """
    _validate_state_gap(state_gap_after_gate_bytes)
    if not (0 <= state_base_mod64 < 64):
        raise ValueError("state base phase must be in 0..63")
    raw_phase = (-state_base_mod64) % 64
    profiles = [simulate_ffn_stages(width, raw_start=color,
                                    state_gap_after_gate_bytes=state_gap_after_gate_bytes)
                for color in range(raw_phase, DCACHE_BYTES, 64)]
    stage_names = profiles[0]["stages"]
    metric_names = ("line_fills", "clean_misses", "dirty_evictions",
                    "explicit_writeback_lines", "invalidated_lines")
    ranges = {}
    for stage_name in stage_names:
        ranges[stage_name] = {}
        for metric in metric_names:
            values = [profile["stages"][stage_name][metric] for profile in profiles]
            ranges[stage_name][metric] = {
                "min": min(values),
                "max": max(values),
                "mean": round(sum(values) / len(values), 3),
            }
    overlap_names = sorted(profiles[0]["set_overlaps"])
    overlap_ranges = {
        name: {
            "min": min(profile["set_overlaps"][name] for profile in profiles),
            "max": max(profile["set_overlaps"][name] for profile in profiles),
        }
        for name in overlap_names
    }
    return {
        "width": width,
        "state_gap_after_gate_bytes": state_gap_after_gate_bytes,
        "raw_color_scenarios": len(profiles),
        "raw_buffer_alignment_bytes": 64,
        "state_base_mod64": state_base_mod64,
        "raw_color_phase_relative_to_state": raw_phase,
        "raw_color_stride_bytes": 64,
        "stage_ranges": ranges,
        "set_overlap_ranges_by_raw_color": overlap_ranges,
        "limits": profiles[0]["limits"],
    }
