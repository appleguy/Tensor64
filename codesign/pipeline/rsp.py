"""SIM: ordered SU/VU issue, architectural interlocks, and uncertain hazards.

ACC/flags have a separate no-interlock diagnostic; we never silently stall
these paths as if silicon had proved that protection. Whole-vector tracking is
conservative for partial lane moves. No functional vector values are produced.
"""
from collections import Counter
from dataclasses import dataclass

from codesign.event_sim.rsp_pipe import Instruction, parse_listing
from .parameters import RSPParameters


@dataclass(frozen=True)
class RSPInstruction:
    instruction: Instruction
    pc: int
    address: int | None = None
    memory_bytes: int = 0
    taken: bool = False
    target_entry: bool = False


@dataclass(frozen=True)
class Hazard:
    index: int
    producer: int
    resource: str
    issue_cycle: int
    available_cycle: int
    protection: str


@dataclass
class RSPResult:
    cycles: int
    instructions: int
    dual_issues: int
    stalls: dict[str, int]
    hazards: tuple[Hazard, ...]
    issue_cycles: tuple[int, ...]
    evidence: str = "SIM / UNCLEAN / uncalibrated"


def decode(text, pc=0):
    return tuple(RSPInstruction(op, pc+4*i) for i, op in enumerate(parse_listing(text)))


def _latency(op, reg, p):
    if reg == "ACC":
        return p.acc_ready.point
    if reg in {"VCO", "VCC", "VCE"}:
        return p.flags_ready.point
    if reg.startswith("$V"):
        return p.vector_ready.point
    return p.scalar_load_ready.point if op.load else p.scalar_alu_ready.point


def _unprotected(reg):
    return reg in {"ACC", "VCO", "VCC", "VCE"}


def simulate_rsp(instructions, parameters=RSPParameters(), *, busy_windows=(), pairing="conservative_v1"):
    """busy_windows: explicit (start,end,'DMEM'|'IMEM') RSP-clock intervals.

    Windows are an exogenous single-port DMA occupancy hypothesis. They do not
    model queueing, PI arbitration or DMA data visibility. Bank/alignment knobs
    are OFF at the default; a nonzero setting is a sensitivity experiment.
    """
    if pairing not in {"conservative_v1", "ares_registers_v1", "ares_registers_v2"}:
        raise ValueError("unknown pairing profile")
    if parameters.dmem_bank_bytes.point < 1:
        raise ValueError("bank sensitivity stride must be positive")
    seq = tuple(instructions)
    if pairing in {"ares_registers_v1", "ares_registers_v2"} and any(e.instruction.op in {"ltv", "stv"} for e in seq):
        raise ValueError("transpose register-group masks need a final-opcode decoder")
    windows = tuple(busy_windows)
    for start, end, port in windows:
        if type(start) is not int or type(end) is not int or start < 0 or end <= start or port not in {"DMEM", "IMEM"}:
            raise ValueError("invalid port occupancy window")
    for i, entry in enumerate(seq):
        if entry.pc < 0 or entry.pc >= 4096 or entry.pc % 4:
            raise ValueError("RSP PC must be word-aligned in 4KiB IMEM")
        if entry.address is not None and not 0 <= entry.address < 4096:
            raise ValueError("DMEM address must be explicitly wrapped to 12 bits")
        if entry.instruction.branch:
            if i+1 >= len(seq) or seq[i+1].pc != (entry.pc+4) % 4096 or seq[i+1].instruction.branch:
                raise ValueError("branch requires a non-branch delay slot")
    ready, writer, loads = {}, {}, set()
    stalls, hazards, issued = Counter(), [], []
    i = cycle = dual = 0
    last_mem_bank = last_mem_cycle = None
    memory_penalty_charged = set()

    def busy(port):
        return any(start <= cycle < end and name == port for start, end, name in windows)

    def blocked(entry):
        op = entry.instruction
        for reg in op.reads:
            if reg != "S:zero" and not _unprotected(reg) and ready.get(reg, 0) > cycle:
                return "register_interlock"
        if op.store and cycle-2 in loads:
            return "load_store_2"
        if entry.memory_bytes and busy("DMEM"):
            return "dmem_dma_port"
        return None

    while i < len(seq):
        if busy("IMEM"):
            stalls["imem_dma_port"] += 1
            cycle += 1
            continue
        entry = seq[i]
        op = entry.instruction
        reason = blocked(entry)
        if reason:
            stalls[reason] += 1
            cycle += 1
            continue
        delay = i > 0 and seq[i-1].instruction.branch
        pair = False
        if not delay and not op.branch and not (entry.target_entry and entry.pc % 8) and i+1 < len(seq):
            nxt = seq[i+1].instruction
            # Whole vector RAW/WAW/WAR conservatively excludes pair hazards.
            conflicts = op.writes & (nxt.reads | nxt.writes)
            if pairing == "conservative_v1":
                conflicts |= nxt.writes & op.reads
            elif pairing == "ares_registers_v2" and nxt.op == "ctc2":
                # SC64 (run_20261116_{1,2}): vmrg+ctc2 VCC WAR does not pair,
                # whereas cfc2+vadd VCO WAR still pairs.
                conflicts |= nxt.writes & op.reads
            conflicts -= {"S:zero"}
            pair = op.unit != nxt.unit and not conflicts
            if pairing == "conservative_v1":
                pair &= not blocked(seq[i+1])
            elif pair and blocked(seq[i+1]):
                # ares Pipeline::end: choose pair first, then wait as a group.
                # Both instructions retain their common issue timestamp.
                stalls["pair_register_or_port_interlock"] += 1
                cycle += 1
                continue
        current = seq[i:i+2] if pair else seq[i:i+1]
        # Charge an optional memory hypothesis once for the whole issue group,
        # including memory in its second slot; recheck readiness/ports afterward.
        penalty = 0
        for j, item in enumerate(current):
            if i+j not in memory_penalty_charged and item.memory_bytes and item.address is not None:
                bank = (item.address // parameters.dmem_bank_bytes.point) % 2
                if bank == last_mem_bank and last_mem_cycle == cycle-1:
                    penalty += parameters.dmem_bank_penalty.point
                    stalls["bank_hypothesis"] += parameters.dmem_bank_penalty.point
                if item.address % min(item.memory_bytes, 16):
                    penalty += parameters.dmem_unaligned_penalty.point
                    stalls["alignment_hypothesis"] += parameters.dmem_unaligned_penalty.point
                memory_penalty_charged.add(i+j)
        if penalty:
            cycle += penalty
            continue
        for j, item in enumerate(current):
            ins = item.instruction
            for reg in sorted(ins.reads):
                if _unprotected(reg) and ready.get(reg, 0) > cycle:
                    if reg == "VCC" and ins.op == "vmrg" and seq[writer[reg]].instruction.op in {"veq", "vne", "vlt", "vge", "vcl", "vch", "vcr"}:
                        # SGI p72 explicitly documents this forwarding path.
                        # Do not turn the broad flags prior into a false warning.
                        continue
                    hazards.append(Hazard(i+j, writer[reg], reg, cycle, ready[reg], "UNKNOWN no-interlock/forwarding path"))
            for reg in ins.writes - {"S:zero"}:
                ready[reg] = cycle + _latency(ins, reg, parameters)
                writer[reg] = i+j
            if ins.load:
                loads.add(cycle)
            if item.memory_bytes and item.address is not None:
                bank = (item.address // parameters.dmem_bank_bytes.point) % 2
                last_mem_bank, last_mem_cycle = bank, cycle
            issued.append(cycle)
        dual += int(pair)
        cycle += 1
        i += len(current)
        if delay and seq[i-2].taken:
            cycle += parameters.branch_bubble.point
            stalls["taken_branch"] += parameters.branch_bubble.point
    return RSPResult(cycle, len(seq), dual, dict(stalls), tuple(hazards), tuple(issued))


def hazard_check(instructions, parameters=RSPParameters()):
    """Return uncertain dependency violations at point and slow prior settings.

    Ordinary GPR/vector dependencies are protected by the documented interlock;
    they are timing stalls. These findings are candidates for physical tests,
    never proof of corruption. ACC is currently one conservative whole resource.
    """
    from dataclasses import replace
    seq = tuple(instructions)
    slow = replace(parameters,
                   acc_ready=replace(parameters.acc_ready, point=parameters.acc_ready.high),
                   flags_ready=replace(parameters.flags_ready, point=parameters.flags_ready.high))
    return {"point": simulate_rsp(seq, parameters).hazards,
            "slow_prior": simulate_rsp(seq, slow).hazards}
