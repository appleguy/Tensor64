"""SIM: ordered SU/VU issue, architectural interlocks, and uncertain hazards.

ACC/flags have a separate no-interlock diagnostic; we never silently stall
these paths as if silicon had proved that protection. Whole-vector tracking is
conservative for partial lane moves. No functional vector values are produced.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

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


# Linked, big-endian IMEM words. RSP Guide, ch. 4-5 and ares/n64/rsp/decoder.cpp.
# Keep dependencies in the shared parser. Do not treat an unsupported word
# as a NOP or infer a branch direction from static layout.
_GPR = ("zero at v0 v1 a0 a1 a2 a3 t0 t1 t2 t3 t4 t5 t6 t7 "
        "s0 s1 s2 s3 s4 s5 s6 s7 t8 t9 k0 k1 gp sp fp ra").split()
_VU = dict(enumerate((
    "vmulf vmulu - - vmudl vmudm vmudn vmudh vmacf vmacu - - vmadl vmadm vmadn vmadh "
    "vadd vsub - vabs vaddc vsubc - - - - - - - vsar - - "
    "vlt veq vne vge vcl vch vcr vmrg vand vnand vor vnor vxor vnxor").split()))


@lru_cache(maxsize=4096)
def _linked_word(word):
    """Return (dependencies, nominal memory width). No DMEM or register values."""
    op, rs, rt, rd = word >> 26, word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
    s, t, d = _GPR[rs], _GPR[rt], _GPR[rd]
    fn, sa, imm = word & 63, word >> 6 & 31, word & 65535
    width, text = 0, None
    if word == 0:
        text = "nop"
    elif op == 0:
        alu = {32:"add", 33:"addu", 34:"sub", 35:"subu", 36:"and", 37:"or",
               38:"xor", 39:"nor", 42:"slt", 43:"sltu"}
        if fn in alu:
            text = f"{alu[fn]} {d},{s},{t}"
        elif fn in (0, 2, 3, 4, 6, 7):
            shift = {0:"sll", 2:"srl", 3:"sra"}[fn & 3]
            text = f"{shift}v {d},{t},{s}" if fn & 4 else f"{shift} {d},{t},{sa}"
        elif fn in (8, 9, 13):
            text = {8:f"jr {s}", 9:f"jalr {d},{s}", 13:"break"}[fn]
    elif op == 1 and rt in (0, 1):
        text = f"{'bltz' if not rt else 'bgez'} {s},{imm}"
    elif op in (2, 3):
        text = f"{'j' if op == 2 else 'jal'} {(word & 1023)*4}"
    elif 4 <= op <= 7:
        text = f"{('beq','bne','blez','bgtz')[op-4]} {s}," + (f"{t}," if op < 6 else "") + str(imm)
    elif 8 <= op <= 15:
        name = ("addi","addiu","slti","sltiu","andi","ori","xori","lui")[op-8]
        text = f"{name} {t},{imm}" if op == 15 else f"{name} {t},{s},{imm}"
    elif op == 16 and rs in (0, 4):
        text = f"{'mfc0' if not rs else 'mtc0'} {t},{rd}"
    elif op == 18:
        if rs in (0, 4):
            text = f"{'mfc2' if not rs else 'mtc2'} {t},$v{rd:02d}[{word>>7&15}]"
        elif rs in (2, 6) and rd < 3:
            text = f"{'cfc2' if rs == 2 else 'ctc2'} {t},{('VCO','VCC','VCE')[rd]}"
        elif rs >= 16 and _VU.get(fn, "-") != "-":
            source = str(rs & 15) if fn == 29 else f"$v{rd:02d},$v{rt:02d}[{rs & 15}]"
            text = f"{_VU[fn]} $v{sa:02d},{source}"
    elif op in (32, 33, 35, 36, 37, 40, 41, 43):
        name = {32:"lb",33:"lh",35:"lw",36:"lbu",37:"lhu",40:"sb",41:"sh",43:"sw"}[op]
        width = (op & 3) + 1
        text = f"{name} {t},{imm}({s})"
    elif op in (50, 58) and rd in (0, 1, 2, 3, 4, 6, 7):
        name = ("l" if op == 50 else "s") + "bsldqrpu"[rd] + "v"
        width = 8 if rd > 4 else 1 << rd
        offset = ((word & 127) ^ 64) - 64
        text = f"{name} $v{rt:02d}[{word>>7&15}],{offset*width}({s})"
    if text is None:
        raise ValueError(f"unsupported linked RSP word 0x{word:08x}")
    ins, = parse_listing(text)
    if ins.op == "jalr":
        from dataclasses import replace
        ins = replace(ins, reads=frozenset({"S:"+s}), writes=frozenset({"S:"+d}))
    return ins, width


def bind_stream(image, pcs, *, base_pc=0, next_pc=None, addresses=None, taken=None):
    """Bind a dynamic path in one immutable IMEM slice to simulate_rsp().

    PCs are byte offsets in [0,4096), including each delay slot. Supply
    next_pc for a cut ending in a delay slot. Optional mappings by dynamic
    instruction index give wrapped DMEM addresses and explicit taken bits
    (required for ambiguous conditional branches to fall-through). Vector
    memory widths are nominal. Indirect targets must come from the trace.
    There is no polling trip-count prediction, DMA window or implicit drain.
    """
    def pc_ok(x):
        return type(x) is int and 0 <= x < 4096 and x % 4 == 0

    if (not isinstance(image, bytes) or not image or len(image) % 4 or
            not pc_ok(base_pc) or base_pc + len(image) > 4096):
        raise ValueError("expected aligned IMEM byte slice")
    pcs = tuple(pcs)
    if not pcs or any(not pc_ok(p) or not base_pc <= p < base_pc + len(image) for p in pcs):
        raise ValueError("missing or out-of-image PC")
    if next_pc is not None and not pc_ok(next_pc):
        raise ValueError("invalid next PC")
    outcomes, addrs = dict(taken or {}), dict(addresses or {})
    seq, entries = [], set()
    for i, pc in enumerate(pcs):
        off = pc - base_pc
        word = int.from_bytes(image[off:off+4], "big")
        ins, width = _linked_word(word)
        after = pcs[i+1] if i+1 < len(pcs) else next_pc
        delay = bool(seq and seq[-1].instruction.branch)
        jump = False
        if ins.branch:
            if delay or i+1 >= len(pcs) or after != (pc+4) % 4096:
                raise ValueError(f"bad delay slot at {i}")
            target = pcs[i+2] if i+2 < len(pcs) else next_pc
            if target is None:
                raise ValueError("missing branch successor")
            explicit = outcomes.pop(i, None)
            if ins.op in {"j", "jal", "jr", "jalr"}:
                jump = True
                if ins.op in {"j", "jal"} and target != (word * 4) % 4096:
                    raise ValueError("wrong absolute target")
            else:
                dest, fall = (pc+4+4*word) % 4096, (pc+8) % 4096
                if (word >> 26) in (4, 5) and (word >> 21 & 31) == (word >> 16 & 31):
                    jump = ins.op == "beq"
                elif dest == fall and type(explicit) is not bool:
                    raise ValueError("ambiguous branch direction")
                else:
                    jump = explicit if dest == fall else target == dest
                if target != (dest if jump else fall):
                    raise ValueError("wrong relative target")
            if explicit is not None and explicit is not jump:
                raise ValueError("branch outcome contradicts PCs")
            if jump:
                entries.add(i+2)
        elif ins.op == "break" and after is not None:
            raise ValueError("stream crosses BREAK")
        elif not delay and after is not None and after != (pc+4) % 4096:
            raise ValueError(f"nonsequential PC after {i}")
        address = addrs.pop(i, None)
        if address is not None and (not width or type(address) is not int or not 0 <= address < 4096):
            raise ValueError("invalid DMEM annotation")
        seq.append(RSPInstruction(ins, pc, address, width, jump, i in entries))
    if outcomes or addrs:
        raise ValueError("unused trace annotations")
    return tuple(seq)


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
