"""RSP instruction issue estimator, not a physical calibration or a correctness oracle.

Cycle rules are intentionally explicit and provenance-labelled.  Only the in-order
SU/VU issue stream is simulated; SP DMA, command dispatch, cache/bus effects,
RSPQ overhead and reciprocal-unit timing are outside this model.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Iterable

EVIDENCE = "SIM-PIPE-UNVALIDATED"
GUIDE = ("SGI Nintendo 64 RSP Programmer's Guide, rev 1.0, "
         "/Volumes/NVM/n64-research/n64-reference/manuals/private/"
         "rights-unclear/sgi-rsp/SGI_Nintendo_64_RSP_Programmers_Guide.txt")
RULES = {
    "in_order_pair": ("SOURCE", GUIDE + ":1282-1298 (printed p.39)"),
    "vector_loads_su": ("SOURCE", GUIDE + ":1332-1341 (printed p.40)"),
    "vu_ready_4": ("SOURCE", GUIDE + ":1459-1462 (printed p.43)"),
    "su_load_ready_3": ("SOURCE", GUIDE + ":1463-1467 (printed p.43)"),
    "su_alu_ready_1": ("SOURCE", GUIDE + ":1465-1467, 1501-1522 (pp.43-44)"),
    "load_store_2": ("SOURCE", GUIDE + ":1468-1471 (printed p.43)"),
    "unaligned_target": ("SOURCE", GUIDE + ":1472-1473 (printed p.43)"),
    "delay_slot_single": ("SOURCE", GUIDE + ":1474-1477 (printed p.43)"),
    "taken_branch_bubble": ("SOURCE", GUIDE + ":1474-1478 (printed p.43)"),
    "acc_dependency": ("UNVERIFIED", GUIDE + ":1155-1180 (accumulator semantics, not forwarding latency)"),
    "flags_dependency": ("UNVERIFIED", GUIDE + ":1184-1228 (VCC/VCO semantics, not ready times)"),
    "simultaneous_raw": ("SOURCE", GUIDE + ":1290-1298 (register conflicts prevent pairing)"),
    "pseudo_and_opaque": ("UNVERIFIED", "Pseudo instructions, DMEM aliasing, reciprocal latency and SP contention not resolved"),
}

SCALAR_REG = re.compile(r"(?<![\w$])(?:zero|at|v[01]|a[0-3]|t[0-9]|s[0-7]|k[01]|gp|sp|fp|ra)(?!\w)")
VECTOR_REG = re.compile(r"\$v(?:0[0-9]|[12][0-9]|3[01])\b")
INSTR_LINE = re.compile(r"^\s*(?:[0-9a-fA-F]+:\s+(?:(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2}){3})\s+)?)?([a-z][a-z0-9.]*)\s*(.*?)\s*$")
BRANCH = {"b", "beq", "bne", "beqz", "bnez", "bgtz", "bgez", "bltz", "blez",
          "j", "jal", "jr", "jalr"}
LOAD = {"lb", "lbu", "lh", "lhu", "lw", "lqv", "llv", "ldv", "lsv", "lbv",
        "lpv", "luv", "lfv", "lrv", "ltv", "mfc0", "mfc2", "cfc2"}
STORE = {"sb", "sh", "sw", "sqv", "slv", "sdv", "ssv", "sbv", "spv", "suv",
         "sfv", "srv", "stv", "mtc0", "mtc2", "ctc2"}
COP_MOVES = {"mfc0", "mtc0", "mfc2", "mtc2", "cfc2", "ctc2"}
VLOAD = {x for x in LOAD if x.startswith("l") and x not in {"lb","lbu","lh","lhu","lw"}}
VSTORE = {x for x in STORE if x.startswith("s") and x not in {"sb","sh","sw"}}
ALU = {"addiu", "addi", "addu", "add", "subu", "sub", "and", "andi", "or", "ori",
       "xor", "xori", "nor", "slt", "slti", "sltu", "sltiu", "sll", "srl", "sra",
       "sllv", "srlv", "srav", "lui", "li", "move", "nop", "break",
       # Scalar integer multiply and HI/LO moves (R4000-style SU).  The model
       # does not resolve the multiply latency; listings that care insert nops.
       "mult", "multu", "mfhi", "mflo", "mthi", "mtlo"}
# Fail closed rather than costing unknown opcodes at one issue cycle.
VECTOR_OPS = {"vnop", "vsar", "vand", "vnand", "vor", "vnor", "vxor", "vnxor",
              "vadd", "vsub", "vaddc", "vsubc", "veq", "vne", "vlt", "vge",
              "vcl", "vch", "vcr", "vmrg", "vabs", "vmudh", "vmadh",
              "vmudl", "vmudm", "vmudn", "vmadm", "vmadn", "vmadl",
              "vmulf", "vmulu", "vmacf", "vmacu",
              # Vector shifts (scalar shift amount in $vX[n] or an immediate).
              "vsll", "vsrl", "vsra"}
# VRCP/RSQ-family operations require a separate (measured) reciprocal model.

FLAGS_IN = {"vmrg": ("VCC",), "vcl": ("VCC", "VCO", "VCE"),
            "vch": ("VCO",), "vcr": ("VCO",), "vadd": ("VCO",),
            "vsub": ("VCO",), "veq": ("VCO",), "vne": ("VCO",),
            "vge": ("VCO",), "vlt": ("VCO",)}
FLAGS_OUT = {"vaddc": ("VCO",), "vsubc": ("VCO",),
             "vlt": ("VCC", "VCO"), "vge": ("VCC", "VCO"),
             "veq": ("VCC", "VCO"), "vne": ("VCC", "VCO"),
             "vcl": ("VCC", "VCO", "VCE"), "vch": ("VCC", "VCO", "VCE"),
             "vcr": ("VCC", "VCO", "VCE"), "vadd": ("VCO",), "vsub": ("VCO",)}
ACC_WRITERS = {"vmudh", "vmadh", "vmudl", "vmudm", "vmudn", "vmadm", "vmadn",
               "vmadl", "vmulf", "vmulu", "vmacf", "vmacu", "vabs",
               "vand", "vnand", "vor", "vnor", "vxor", "vnxor",
               "vadd", "vsub", "vaddc", "vsubc", "veq", "vne", "vlt", "vge"}
ACC_READERS = {"vmadh", "vmadl", "vmadm", "vmadn", "vmacf", "vmacu", "vsar"}

@dataclass(frozen=True)
class Instruction:
    op: str
    operands: tuple[str, ...]
    unit: str
    reads: frozenset[str]
    writes: frozenset[str]
    load: bool = False
    store: bool = False
    branch: bool = False
    original: str = ""

@dataclass(frozen=True)
class Issue:
    cycle: int
    indices: tuple[int, ...]
    ops: tuple[str, ...]

@dataclass(frozen=True)
class PipeResult:
    cycles: int
    single: int
    dual: int
    stalls: dict[str, int]
    issues: tuple[Issue, ...]
    instruction_count: int
    evidence: str = EVIDENCE

    @property
    def dual_pct(self) -> float:
        return 100 * self.dual / self.cycles if self.cycles else 0.0

    def as_dict(self) -> dict:
        return {"cycles": self.cycles, "single_issue": self.single,
                "dual_issue": self.dual, "dual_issue_pct": round(self.dual_pct, 3),
                "stall_cycles": dict(self.stalls), "instructions": self.instruction_count,
                "evidence": self.evidence}

def _regs(s: str) -> set[str]:
    vector = {x.upper() for x in VECTOR_REG.findall(s)}
    without = VECTOR_REG.sub("", s)
    return vector | {"S:" + x for x in SCALAR_REG.findall(without)}

def parse_listing(text: str, *, macros: dict[str, str] | None = None) -> tuple[Instruction, ...]:
    """Parse straight-line .S/objdump. Macro expansion is explicit, not a C preprocessor."""
    out: list[Instruction] = []
    macros = macros or {}
    for raw in text.splitlines():
        if re.match(r"^\s*#\s*(?:if|ifdef|ifndef|elif|else|endif|define|include)\b", raw):
            raise ValueError("conditional preprocessing must be resolved before RSP parsing")
        line = raw.split("#", 1)[0].split("//", 1)[0].strip()
        if not line or line.startswith(("/*", "*", ".set", ".align", ".text", ".endm",
                                         ".macro", ".globl", ".ifdef", ".endif", ".else")):
            continue
        if line.endswith(":") or line.startswith("<"):
            continue
        if line in macros:
            out.extend(parse_listing(macros[line], macros=macros))
            continue
        match = INSTR_LINE.match(line)
        if not match:
            raise ValueError("unparsed instruction: " + raw)
        op, args = match.groups()
        if op.startswith("."):
            raise ValueError("unsupported directive: " + raw)
        if not (op in LOAD | STORE | BRANCH | ALU or op in VECTOR_OPS):
            raise ValueError("unsupported RSP mnemonic: " + op)
        operands = tuple(x.strip() for x in args.split(",") if x.strip())
        allregs = _regs(args)
        vu = op.startswith("v") and op not in {"vload", "vstore"}
        # Vector memory operations and COP2 moves are SU, despite touching V registers.
        if op in VLOAD | VSTORE or op in {"mfc2", "mtc2", "cfc2", "ctc2"}:
            vu = False
        dest = _regs(operands[0]) if operands and op not in BRANCH | STORE | {"nop", "break"} else set()
        if op in VLOAD:
            dest = _regs(operands[0])
        if op == "mtc2" or op == "ctc2":
            dest = _regs(operands[1]) if len(operands) > 1 else set()
        if op == "mtc0":
            dest = set()
        if op == "ctc2":
            control = operands[1].upper() if len(operands) > 1 else ""
            dest = {flag for flag in ("VCO", "VCC", "VCE") if control.endswith(flag)}
        if op == "jal":
            dest = {"S:ra"}
        reads = _regs(",".join(operands[1:])) if dest else allregs
        if op in {"addiu", "addi", "slti", "sltiu"} and len(operands) == 2:
            reads |= dest  # assembler shorthand: addiu t4,2 means t4=t4+2
        if op in {"mtc2", "ctc2"}:
            reads = _regs(operands[0]) if operands else set()
        if op in VSTORE | {"sb", "sh", "sw"}:
            reads = allregs
        if op in {"vadd", "vsub"}:
            reads |= set(FLAGS_IN[op])
        reads |= set(FLAGS_IN.get(op, ()))
        if op == "cfc2" and len(operands) > 1:
            reads |= {flag for flag in ("VCO", "VCC", "VCE")
                      if operands[1].upper().endswith(flag)}
        writes = dest | set(FLAGS_OUT.get(op, ()))
        if op in ACC_READERS:
            reads.add("ACC")
        if op in ACC_WRITERS:
            writes.add("ACC")
        # Vector two-address forms, e.g. VMAD*, read accumulator; no scalar ALU reads implicit destination.
        out.append(Instruction(op, operands, "VU" if vu else "SU",
                               frozenset(reads), frozenset(writes),
                               op in LOAD | COP_MOVES, op in STORE | COP_MOVES,
                               op in BRANCH, raw.strip()))
    return tuple(out)

def _latency(inst: Instruction, reg: str) -> int:
    if reg == "ACC" or reg in {"VCO", "VCC", "VCE"}:
        return 1  # unverified forwarding assumption; explicitly not a GUIDE latency
    if reg.startswith("$V"):
        return 4
    return 3 if inst.load else 1

def _cause(reg: str, writer: Instruction) -> str:
    if reg == "ACC":
        return "acc_raw"
    if reg in {"VCO", "VCC", "VCE"}:
        return "flags_raw"
    return "vu_raw" if reg.startswith("$V") else ("su_load_raw" if writer.load else "su_raw")

def simulate(instructions: Iterable[Instruction], *, repeat: int = 1,
             branch_target_aligned: bool = True) -> PipeResult:
    """Loop repeats require a trailing branch plus delay instruction; taken except final repeat."""
    seq = tuple(instructions)
    if type(repeat) is not int or repeat < 1:
        raise ValueError("repeat must be positive int")
    if not seq:
        return PipeResult(0, 0, 0, {}, (), 0)
    if len(seq) * repeat > 1_000_000:
        raise ValueError("instruction listing exceeds issue-trace safety limit")
    if any(seq[index - 1].branch and op.branch
           for index, op in enumerate(seq) if index):
        raise ValueError("branch cannot appear in a delay slot")
    if any(op.branch for index, op in enumerate(seq) if index != len(seq) - 2):
        raise ValueError("internal control flow is not a supported straight-line/loop listing")
    if repeat > 1 and (len(seq) < 2 or not seq[-2].branch):
        raise ValueError("repeated block must end with a branch and its delay slot")
    expanded = seq * repeat
    ready: dict[str, int] = {}
    writers: dict[str, Instruction] = {}
    loads: set[int] = set()
    stall = Counter()
    issues: list[Issue] = []
    i = 0
    cycle = 0
    single = dual = 0
    while i < len(expanded):
        inst = expanded[i]
        delay = i > 0 and expanded[i-1].branch
        if delay and inst.branch:
            raise ValueError("branch cannot appear in a delay slot")
        if inst.branch and i == len(expanded)-1:
            raise ValueError("branch has no delay slot")
        blocked = [(ready[r], _cause(r, writers[r]))
                   for r in inst.reads if ready.get(r, 0) > cycle]
        if inst.store and cycle - 2 in loads:
            blocked.append((cycle + 1, "load_store_2"))
        if blocked:
            until, cause = max(blocked, key=lambda x: (x[0], x[1]))
            stall[cause] += 1
            cycle += 1
            continue
        # Non-64-bit aligned entrypoint must first issue singly.
        can_pair = not delay and (branch_target_aligned or i % len(seq) != 0)
        pair = False
        if can_pair and i + 1 < len(expanded):
            nxt = expanded[i+1]
            second_is_delay = inst.branch
            if not second_is_delay:
                if inst.unit != nxt.unit and not (inst.branch and nxt.branch):
                    # A second instruction cannot consume or overwrite the first one's output
                    # in the same issue cycle. Source-order WAR is allowed for disjoint SU/VU.
                    same_cycle_hazard = bool(inst.writes & (nxt.reads | nxt.writes))
                    same_cycle_hazard |= bool(nxt.writes & inst.reads)
                    next_blocked = any(ready.get(r, 0) > cycle for r in nxt.reads)
                    next_blocked |= nxt.store and cycle - 2 in loads
                    pair = not (same_cycle_hazard or next_blocked)
        current = (inst, expanded[i+1]) if pair else (inst,)
        for one in current:
            for reg in one.writes:
                ready[reg] = cycle + _latency(one, reg)
                writers[reg] = one
            if one.load:
                loads.add(cycle)
        indices = tuple(range(i, i + len(current)))
        issues.append(Issue(cycle, indices, tuple(x.op for x in current)))
        if pair:
            dual += 1
        else:
            single += 1
        cycle += 1
        i += len(current)
        if delay and i % len(seq) == 0 and i < len(expanded):
            # Taken back-edge bubble follows delay slot; empty on final not-taken branch.
            stall["taken_branch"] += 1
            cycle += 1
    return PipeResult(cycle, single, dual, dict(stall), tuple(issues), len(expanded))
