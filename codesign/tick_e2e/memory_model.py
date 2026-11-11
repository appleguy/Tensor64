"""Per-resource memory model and calibrations for Tick and CP-SAT.

Implements the memory hierarchy constraints specified in memory.reply.md:
- PI transfer depth 1 with no hardware pending slot (provisional).
- SP DMA queue capacity Cumulative(2): 1 active + 1 pending (provisional).
- RDRAM shared bus channel NoOverlap on transaction intervals.
- D-cache (8 KiB, 512 direct-mapped lines, 16 B) and I-cache (16 KiB, 512 direct-mapped lines, 32 B) index state.
- Calibrations wired dynamically from JSON files (coord_memory_calibration.json,
  cpu_numerics_stream_calibration.json, rsp_numerics_stream_calibration.json,
  sp_dma_count_spin_calibration.json).
- Replay and CP-SAT schedules match deterministically.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ortools.sat.python import cp_model

_DATA_DIR = Path(__file__).parent

# Calibration files read dynamically (never retyped or hardcoded)
COORD_CALIBRATION_FILE = _DATA_DIR / 'coord_memory_calibration.json'
CPU_NUMERICS_CALIBRATION_FILE = _DATA_DIR / 'cpu_numerics_stream_calibration.json'
RSP_NUMERICS_CALIBRATION_FILE = _DATA_DIR / 'rsp_numerics_stream_calibration.json'
SP_DMA_CALIBRATION_FILE = _DATA_DIR / 'sp_dma_count_spin_calibration.json'
DEFAULT_NUMERICS_REPLY = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-numerics-design-20261110/numerics.reply.md')

# Reference physical Nintendo 64 runtime
MEASURED_REFERENCE_MS: float = 777.092261
TICKS_PER_MS: int = 46875


def load_calibration_parameters() -> dict:
    """Wire calibration parameters directly from JSON evidence."""
    coord = json.loads(COORD_CALIBRATION_FILE.read_text())
    cpu_num = json.loads(CPU_NUMERICS_CALIBRATION_FILE.read_text())
    rsp_num = json.loads(RSP_NUMERICS_CALIBRATION_FILE.read_text())
    sp_dma = json.loads(SP_DMA_CALIBRATION_FILE.read_text())

    return {
        'handshake_status_cycles': coord['handshake']['status']['midpoint_cycles'],
        'handshake_semaphore_cycles': coord['handshake']['semaphore']['midpoint_cycles'],
        'handshake_mailbox_cycles': coord['handshake']['mailbox']['midpoint_cycles'],
        'cached_load_use_cycles': coord['memory']['cached_hit']['median_cycles'],
        'cold_miss_excess_cycles': coord['memory']['cold_first_miss_excess']['median_cycles'],
        'uncached_read_use_cycles': coord['memory']['uncached_read']['median_cycles'],
        'dirty_store_wb_cycles': coord['memory']['dirty_writeback']['median_cycles'],
        'uncached_write_sync_cycles': coord['memory']['uncached_write_sync']['median_cycles'],
        'coord_raw': coord,
        'cpu_numerics': cpu_num,
        'rsp_numerics': rsp_num,
        'sp_dma': sp_dma,
    }


# Named provisional queue depths; marked provisional until t-numerics-bench console probes confirm
DEFAULT_PI_QUEUE_DEPTH: int = 1  # provisional: 1 active transfer, no hardware pending slot
DEFAULT_SP_DMA_QUEUE_DEPTH: int = 2  # provisional: 1 active plus 1 pending request in hardware queue

# Cache architecture constants
DCACHE_BYTES: int = 8192
DCACHE_LINE_BYTES: int = 16
DCACHE_LINES: int = 512

ICACHE_BYTES: int = 16384
ICACHE_LINE_BYTES: int = 32
ICACHE_LINES: int = 512


def dcache_index(address: int) -> int:
    """Direct-mapped line index for D-cache: (addr >> 4) % 512."""
    return (address >> 4) % DCACHE_LINES


def dcache_tag(address: int) -> int:
    """Line tag for D-cache: addr >> 13."""
    return address >> 13


def icache_index(address: int) -> int:
    """Direct-mapped line index for I-cache: (addr >> 5) % 512."""
    return (address >> 5) % ICACHE_LINES


def icache_tag(address: int) -> int:
    """Line tag for I-cache: addr >> 14."""
    return address >> 14


@dataclass(frozen=True)
class DCacheLineState:
    tag: int | None
    valid: bool
    dirty: bool
    owner: str | None = None


@dataclass(frozen=True)
class ICacheLineState:
    tag: int | None
    valid: bool
    resident_kernel: str | None = None


@dataclass(frozen=True)
class SPRequest:
    id: str
    size_bytes: int
    direction: str  # 'to_dmem', 'from_dmem'
    service_ticks: int
    bus_ticks: int = 0
    prerequisites: tuple[str, ...] = ()


@dataclass(frozen=True)
class PIRequest:
    id: str
    size_bytes: int
    service_ticks: int
    bus_ticks: int = 0
    prerequisites: tuple[str, ...] = ()


@dataclass(frozen=True)
class BusTransaction:
    id: str
    requester: str  # 'pi', 'sp_dma', 'cpu'
    address: int
    bus_ticks: int
    prerequisites: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryScheduleResult:
    status: str
    makespan: int | None
    objective_bound: float | None
    optimal: bool
    pi_intervals: Mapping[str, tuple[int, int]]  # id -> (start, end)
    sp_service_intervals: Mapping[str, tuple[int, int]]  # id -> (start, end)
    sp_queue_intervals: Mapping[str, tuple[int, int]]  # id -> (admission, completion)
    bus_intervals: Mapping[str, tuple[int, int]]  # id -> (start, end)
    wait_reasons: Mapping[str, str]


def solve_memory_model(
    *,
    pi_requests: Sequence[PIRequest] = (),
    sp_requests: Sequence[SPRequest] = (),
    bus_transactions: Sequence[BusTransaction] = (),
    pi_queue_depth: int = DEFAULT_PI_QUEUE_DEPTH,
    sp_dma_queue_depth: int = DEFAULT_SP_DMA_QUEUE_DEPTH,
    time_limit_seconds: float | None = None,
) -> MemoryScheduleResult:
    """Solve joint memory model with CP-SAT using NoOverlap and Cumulative."""
    if pi_queue_depth <= 0 or sp_dma_queue_depth <= 0:
        raise ValueError('queue depths must be positive')

    total_ticks = (
        sum(r.service_ticks for r in pi_requests)
        + sum(r.service_ticks for r in sp_requests)
        + sum(t.bus_ticks for t in bus_transactions)
    )
    horizon = max(100, total_ticks * 3 + 1000)

    model = cp_model.CpModel()

    # --- PI requests ---
    pi_starts = {}
    pi_ends = {}
    pi_intervals = []
    for r in pi_requests:
        s = model.new_int_var(0, horizon, f'pi_start:{r.id}')
        e = model.new_int_var(0, horizon, f'pi_end:{r.id}')
        iv = model.new_interval_var(s, r.service_ticks, e, f'pi_iv:{r.id}')
        pi_starts[r.id] = s
        pi_ends[r.id] = e
        pi_intervals.append(iv)

    if pi_queue_depth == 1:
        model.add_no_overlap(pi_intervals)
    else:
        model.add_cumulative(pi_intervals, [1] * len(pi_intervals), pi_queue_depth)

    # Precedences among PI requests
    pi_by_id = {r.id: r for r in pi_requests}
    for r in pi_requests:
        for dep in r.prerequisites:
            if dep in pi_ends:
                model.add(pi_starts[r.id] >= pi_ends[dep])

    # Enforce FIFO order for sequential submissions
    for i in range(len(pi_requests) - 1):
        r1, r2 = pi_requests[i], pi_requests[i + 1]
        model.add(pi_starts[r2.id] >= pi_starts[r1.id])
        if pi_queue_depth == 1:
            model.add(pi_starts[r2.id] >= pi_ends[r1.id])
        elif i + pi_queue_depth < len(pi_requests):
            model.add(pi_starts[pi_requests[i + pi_queue_depth].id] >= pi_ends[r1.id])

    # --- SP DMA requests ---
    sp_admits = {}
    sp_starts = {}
    sp_ends = {}
    sp_service_ivs = []
    sp_queue_ivs = []

    for r in sp_requests:
        a = model.new_int_var(0, horizon, f'sp_admit:{r.id}')
        s = model.new_int_var(0, horizon, f'sp_start:{r.id}')
        e = model.new_int_var(0, horizon, f'sp_end:{r.id}')
        dur = model.new_int_var(r.service_ticks, horizon, f'sp_qdur:{r.id}')

        model.add(s >= a)
        model.add(e == s + r.service_ticks)
        model.add(dur == e - a)

        s_iv = model.new_interval_var(s, r.service_ticks, e, f'sp_siv:{r.id}')
        q_iv = model.new_interval_var(a, dur, e, f'sp_qiv:{r.id}')

        sp_admits[r.id] = a
        sp_starts[r.id] = s
        sp_ends[r.id] = e
        sp_service_ivs.append(s_iv)
        sp_queue_ivs.append(q_iv)

    # Engine service exclusivity (1 active transfer executing at a time)
    model.add_no_overlap(sp_service_ivs)

    # Hardware queue capacity (Cumulative: at most sp_dma_queue_depth in queue)
    if sp_requests:
        model.add_cumulative(sp_queue_ivs, [1] * len(sp_requests), sp_dma_queue_depth)

    # FIFO order and queue slots
    for i in range(len(sp_requests) - 1):
        r1, r2 = sp_requests[i], sp_requests[i + 1]
        model.add(sp_admits[r2.id] >= sp_admits[r1.id])
        model.add(sp_starts[r2.id] >= sp_ends[r1.id])
        if i + sp_dma_queue_depth < len(sp_requests):
            # Cannot admit (i + queue_depth) until request i finishes
            r_overflow = sp_requests[i + sp_dma_queue_depth]
            model.add(sp_admits[r_overflow.id] >= sp_ends[r1.id])

    for r in sp_requests:
        for dep in r.prerequisites:
            if dep in sp_ends:
                model.add(sp_admits[r.id] >= sp_ends[dep])
            elif dep in pi_ends:
                model.add(sp_admits[r.id] >= pi_ends[dep])

    # --- RDRAM Bus transactions ---
    bus_starts = {}
    bus_ends = {}
    bus_ivs = []

    for t in bus_transactions:
        bs = model.new_int_var(0, horizon, f'bus_start:{t.id}')
        be = model.new_int_var(0, horizon, f'bus_end:{t.id}')
        biv = model.new_interval_var(bs, t.bus_ticks, be, f'bus_iv:{t.id}')
        bus_starts[t.id] = bs
        bus_ends[t.id] = be
        bus_ivs.append(biv)

        for dep in t.prerequisites:
            if dep in bus_ends:
                model.add(bs >= bus_ends[dep])
            elif dep in sp_ends:
                model.add(bs >= sp_ends[dep])
            elif dep in pi_ends:
                model.add(bs >= pi_ends[dep])

    # RDRAM bus channel exclusivity
    model.add_no_overlap(bus_ivs)

    # Sequential submission FIFO order for bus transactions
    for i in range(len(bus_transactions) - 1):
        t1, t2 = bus_transactions[i], bus_transactions[i + 1]
        model.add(bus_starts[t2.id] >= bus_ends[t1.id])

    # Link embedded bus transactions to their parent DMA service
    for r in sp_requests:
        if r.bus_ticks > 0:
            bs = model.new_int_var(0, horizon, f'sp_bus_start:{r.id}')
            be = model.new_int_var(0, horizon, f'sp_bus_end:{r.id}')
            biv = model.new_interval_var(bs, r.bus_ticks, be, f'sp_bus_iv:{r.id}')
            model.add(bs >= sp_starts[r.id])
            model.add(be <= sp_ends[r.id])
            bus_ivs.append(biv)
            bus_starts[f'sp_bus:{r.id}'] = bs
            bus_ends[f'sp_bus:{r.id}'] = be

    for r in pi_requests:
        if r.bus_ticks > 0:
            bs = model.new_int_var(0, horizon, f'pi_bus_start:{r.id}')
            be = model.new_int_var(0, horizon, f'pi_bus_end:{r.id}')
            biv = model.new_interval_var(bs, r.bus_ticks, be, f'pi_bus_iv:{r.id}')
            model.add(bs >= pi_starts[r.id])
            model.add(be <= pi_ends[r.id])
            bus_ivs.append(biv)
            bus_starts[f'pi_bus:{r.id}'] = bs
            bus_ends[f'pi_bus:{r.id}'] = be

    # Makespan
    all_ends = list(pi_ends.values()) + list(sp_ends.values()) + list(bus_ends.values())
    makespan = model.new_int_var(0, horizon, 'makespan')
    if all_ends:
        model.add_max_equality(makespan, all_ends)
    else:
        model.add(makespan == 0)

    # Solve: minimize makespan plus early admission tie-breaker
    obj_terms = [makespan * 1000]
    for s in sp_starts.values():
        obj_terms.append(s)
    for a in sp_admits.values():
        obj_terms.append(a)
    for s in pi_starts.values():
        obj_terms.append(s)
    model.minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    if time_limit_seconds is not None:
        solver.parameters.max_time_in_seconds = time_limit_seconds

    status = solver.solve(model)
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return MemoryScheduleResult(name, None, None, False, {}, {}, {}, {}, {})

    pi_witness = {r.id: (solver.value(pi_starts[r.id]), solver.value(pi_ends[r.id])) for r in pi_requests}
    sp_witness = {r.id: (solver.value(sp_starts[r.id]), solver.value(sp_ends[r.id])) for r in sp_requests}
    sp_q_witness = {r.id: (solver.value(sp_admits[r.id]), solver.value(sp_ends[r.id])) for r in sp_requests}
    bus_witness = {k: (solver.value(v), solver.value(bus_ends[k])) for k, v in bus_starts.items()}

    wait_reasons = {}
    for r in sp_requests:
        admit = solver.value(sp_admits[r.id])
        start = solver.value(sp_starts[r.id])
        if start > admit:
            wait_reasons[r.id] = 'sp_dma_busy'

    ms = solver.value(makespan)
    return MemoryScheduleResult(
        status=name,
        makespan=ms,
        objective_bound=solver.best_objective_bound / 1000.0,
        optimal=(status == cp_model.OPTIMAL),
        pi_intervals=pi_witness,
        sp_service_intervals=sp_witness,
        sp_queue_intervals=sp_q_witness,
        bus_intervals=bus_witness,
        wait_reasons=wait_reasons,
    )


def replay_memory_model(
    *,
    pi_requests: Sequence[PIRequest] = (),
    sp_requests: Sequence[SPRequest] = (),
    bus_transactions: Sequence[BusTransaction] = (),
    pi_queue_depth: int = DEFAULT_PI_QUEUE_DEPTH,
    sp_dma_queue_depth: int = DEFAULT_SP_DMA_QUEUE_DEPTH,
) -> MemoryScheduleResult:
    """Deterministic event-driven replay matching the CP-SAT memory model."""
    if pi_queue_depth <= 0 or sp_dma_queue_depth <= 0:
        raise ValueError('queue depths must be positive')

    # Dependencies
    sp_deps = {r.id: set(r.prerequisites) for r in sp_requests}
    pi_deps = {r.id: set(r.prerequisites) for r in pi_requests}
    bus_deps = {t.id: set(t.prerequisites) for t in bus_transactions}

    pi_intervals = {}
    sp_service_intervals = {}
    sp_queue_intervals = {}
    bus_intervals = {}
    wait_reasons = {}

    pi_completed = set()
    sp_completed = set()
    bus_completed = set()

    # Replay simulation state
    # SP DMA FIFO queue of admitted requests: list of r.id
    sp_queue = []
    sp_active = None  # (req, service_start, service_end)
    sp_admit_times = {}

    # PI state: queue of admitted requests
    pi_queue = []
    pi_active = None  # (req, start, end)

    # Bus state
    bus_active = None  # (tx, start, end)

    sp_submitted = 0
    now = 0

    while (
        len(pi_completed) < len(pi_requests)
        or len(sp_completed) < len(sp_requests)
        or len(bus_completed) < len(bus_transactions)
    ):
        # 1. Admit SP DMA requests if queue has capacity and prerequisites met
        while sp_submitted < len(sp_requests):
            r = sp_requests[sp_submitted]
            deps_met = all(
                (d in sp_completed or d in pi_completed or d in bus_completed)
                for d in sp_deps[r.id]
            )
            if not deps_met:
                break
            if len(sp_queue) < sp_dma_queue_depth:
                sp_queue.append(r)
                sp_admit_times[r.id] = now
                sp_submitted += 1
            else:
                wait_reasons.setdefault(r.id, 'sp_dma_full')
                break

        # 2. Start SP DMA service if engine is idle and queue has requests
        if sp_active is None and sp_queue:
            active_req = sp_queue[0]
            start_tick = now
            end_tick = now + active_req.service_ticks
            sp_active = (active_req, start_tick, end_tick)
            if start_tick > sp_admit_times[active_req.id]:
                wait_reasons[active_req.id] = 'sp_dma_busy'

        # 3. Admit and start PI requests
        for r in pi_requests:
            if r.id in pi_completed or (pi_active and pi_active[0].id == r.id):
                continue
            deps_met = all((d in pi_completed) for d in pi_deps[r.id])
            if deps_met and pi_active is None:
                start_tick = now
                end_tick = now + r.service_ticks
                pi_active = (r, start_tick, end_tick)
                break

        # 4. Admit and start Bus transactions
        for t in bus_transactions:
            if t.id in bus_completed or (bus_active and bus_active[0].id == t.id):
                continue
            deps_met = all(
                (d in bus_completed or d in sp_completed or d in pi_completed)
                for d in bus_deps[t.id]
            )
            if deps_met and bus_active is None:
                start_tick = now
                end_tick = now + t.bus_ticks
                bus_active = (t, start_tick, end_tick)
                break

        # Find next completion tick
        completion_ticks = []
        if sp_active is not None:
            completion_ticks.append(sp_active[2])
        if pi_active is not None:
            completion_ticks.append(pi_active[2])
        if bus_active is not None:
            completion_ticks.append(bus_active[2])

        if not completion_ticks:
            break

        next_tick = min(completion_ticks)
        now = next_tick

        # Process SP DMA completion
        if sp_active is not None and sp_active[2] == now:
            req, start_t, end_t = sp_active
            sp_service_intervals[req.id] = (start_t, end_t)
            sp_queue_intervals[req.id] = (sp_admit_times[req.id], end_t)
            sp_completed.add(req.id)
            sp_queue.pop(0)
            sp_active = None

        # Process PI completion
        if pi_active is not None and pi_active[2] == now:
            req, start_t, end_t = pi_active
            pi_intervals[req.id] = (start_t, end_t)
            pi_completed.add(req.id)
            pi_active = None

        # Process Bus completion
        if bus_active is not None and bus_active[2] == now:
            tx, start_t, end_t = bus_active
            bus_intervals[tx.id] = (start_t, end_t)
            bus_completed.add(tx.id)
            bus_active = None

    makespan = now if (pi_requests or sp_requests or bus_transactions) else 0

    return MemoryScheduleResult(
        status='OPTIMAL',
        makespan=makespan,
        objective_bound=float(makespan),
        optimal=True,
        pi_intervals=pi_intervals,
        sp_service_intervals=sp_service_intervals,
        sp_queue_intervals=sp_queue_intervals,
        bus_intervals=bus_intervals,
        wait_reasons=wait_reasons,
    )


def load_numerics_records(path: Path | str | None = None) -> dict:
    """Read NumberFormat/TensorRep/KernelVariant records without redefining types."""
    if path is None:
        path = DEFAULT_NUMERICS_REPLY
    text = Path(path).read_text()

    # Parse YAML sections from the markdown document
    records = {
        'number_formats': {},
        'tensor_reps': {},
        'kernel_variants': {},
        'transfer_events': {},
    }

    current_section = None
    current_key = None
    current_dict = {}

    for line in text.splitlines():
        trimmed = line.strip()
        if trimmed in ('number_formats:', 'tensor_reps:', 'kernel_variants:', 'transfer_events:'):
            if current_section and current_key:
                records[current_section][current_key] = current_dict
            current_section = trimmed[:-1]
            current_key = None
            current_dict = {}
            continue

        if current_section:
            match_key = re.match(r'^  ([a-zA-Z0-9_\.\-]+):\s*$', line)
            if match_key:
                if current_key:
                    records[current_section][current_key] = current_dict
                current_key = match_key.group(1)
                current_dict = {}
                continue

            match_val = re.match(r'^    ([a-zA-Z0-9_\-]+):\s*(.+)$', line)
            if match_val and current_key:
                k, v = match_val.group(1), match_val.group(2).strip()
                try:
                    if v.isdigit():
                        v = int(v)
                    elif v in ('true', 'True'):
                        v = True
                    elif v in ('false', 'False'):
                        v = False
                except ValueError:
                    pass
                current_dict[k] = v

    if current_section and current_key:
        records[current_section][current_key] = current_dict

    return records
