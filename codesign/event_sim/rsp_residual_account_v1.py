#!/usr/bin/env python3
"""Bottom-up accounting of the production RSP GEMV outside-loop time (SIM, CPU only).

Question: the RSP-only DMA composite (nodma 867.96 + prod arm 118.03 = 985.99 clk/tile) leaves 55-76 clk/tile
unexplained against the SOL5 production GEMV stage (1060.8 clk/tile).  This script prices what the production
kernel `benchmarks/n64/kernels/rsp_scaled_i4.S` (ScaledGemv_Batch) executes outside the 4-iteration inner
block, for the real decoder GEMV shapes, from three layers, every input labelled:

  SIM-PIPE                  instruction paths: dynamic traces extracted by label from the kernel source and
                            costed by `rsp_pipe.simulate`, DMA engine idle at each poll (Pipe excludes DMA).
                            Branch convention of benchmarks/n64/rsp_dma_hide_probe/predict_pipe.py: a branch is
                            a same-read placeholder op and every taken control transfer adds one bubble.
  SIM-TICK-PHYS-CALIBRATED  SP-DMA components from `sp_dma_term` (fit on the rsp_dma_hide_probe PHYS arms).  The
                            part not already in the Pipe path of the same event is the "remainder".
  PHYS                      recorded console numbers (stopwatch A / E, per-command RSP time from the Tick
                            calibration).  Comparisons against them are POST-HOC: they were seen before the model.
  HEUR                      exposed-wait terms the probes did not isolate (chunk-start weight+scale DMA, the
                            output DMA at the next chunk's idle poll, CPU/rspq command overhead).  Given as ranges.

Nothing here is a console result.  Run: python3 -m codesign.event_sim.rsp_residual_account_v1 [--json] [--recompute-phys] [--arms]
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from . import rsp_pipe as pipe
from . import sp_dma_term as dma

ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "benchmarks/n64/kernels/rsp_scaled_i4.S"
PROBE_NODMA = ROOT / "benchmarks/n64/rsp_dma_hide_probe/rsp_dma_nodma.S"
PROBE_EMPTY = ROOT / "benchmarks/n64/rsp_stopwatch_probe/rsp_stopwatch_empty.S"
PREDICT_PIPE = ROOT / "benchmarks/n64/rsp_dma_hide_probe/predict_pipe.py"

# ---------------------------------------------------------------------------------------------------------------
# libdragon rsp_dma.inc (the DMA helpers every kernel and probe links); text copied verbatim so tests need no SDK.
# Locator: libdragon include/rsp_dma.inc, lines 72-140 (DMAOut..DMAExec..JrRa) and the DMAWaitIdle stub (lines 150-153);
# `$1` is spelled `at` so Pipe sees the register.
HELPER_TEXT = """
DMAOutAsync:
    b DMAExec
    li t2, DMA_OUT_ASYNC
DMAInAsync:
    b DMAExec
    li t2, DMA_IN_ASYNC
DMAIn:
    li t2, DMA_IN
DMAExec:
    mfc0 at, COP0_DMA_FULL
    bnez at, DMAExec
    andi at, t0, 0xFFF
    sub at, t1, at
    addi at, -1
    sll at, 20
    or at, t0
    mtc0 s0, COP0_DMA_RAMADDR
    bgez t2, DMAIn1
    mtc0 s4, COP0_DMA_SPADDR
    b DMAInEnd
    mtc0 at, COP0_DMA_WRITE
DMAIn1:
    mtc0 at, COP0_DMA_READ
DMAInEnd:
    andi at, s0, 7
    add s4, at
    andi t2, 0xF
SpStatusWait:
DMAWaitLoop:
    mfc0 at, COP0_SP_STATUS
DMAWaitLoop2:
    and at, t2
    bnez at, DMAWaitLoop2
    mfc0 at, COP0_SP_STATUS
JrRa:
    jr ra
    nop
DMAWaitIdle:
    b DMAWaitLoop
    li t2, SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL
"""

COND = {"beq", "bne", "beqz", "bnez", "bgtz", "bgez", "bltz", "blez"}
UNCOND = {"b", "j"}
LABEL = re.compile(r"^([.A-Za-z_][\w.$]*):\s*(.*)$")


def _clean(raw: str) -> str:
    line = raw.split("#", 1)[0].split("//", 1)[0].strip()
    return line


def parse_items(text: str):
    """-> list of ('label', name) | ('ins', op, operands, raw).  Directives are dropped; #if lines are refused."""
    items = []
    for raw in text.splitlines():
        if re.match(r"^\s*#\s*(?:if|ifdef|ifndef|elif|else|endif|define|include)\b", raw):
            if re.match(r"^\s*#\s*(?:if|ifdef|ifndef|elif|else)\b", raw):
                raise ValueError("conditional preprocessing inside an extracted region: " + raw)
            continue
        line = _clean(raw)
        while line:
            m = LABEL.match(line)
            if not m:
                break
            items.append(("label", m.group(1)))
            line = m.group(2).strip()
        if not line or line.startswith("."):
            continue
        op, _, rest = line.partition(" ")
        operands = [x.strip() for x in rest.split(",") if x.strip()]
        items.append(("ins", op, operands, line))
    return items


def _find_kernel_region(text: str) -> str:
    """ScaledGemv_Batch .. end of file; asserts it holds no preprocessor conditionals."""
    start = text.index("\nScaledGemv_Batch:")
    return text[start:]


def kernel_macros(text: str) -> dict[str, str]:
    m = re.search(r"\.macro unpack_preloaded\n(.*?)\n\.endm", text, re.S)
    if not m:
        raise ValueError("unpack_preloaded macro not found")
    return {"unpack_preloaded": m.group(1)}


@dataclass(frozen=True)
class Path_:
    name: str
    cycles: int
    instructions: int
    taken: int
    label: str = "SIM-PIPE"


class Program:
    """Flow-following tracer over a label table.  Policy maps a branch target label to taken (bool)."""

    def __init__(self, text: str, helpers: str = HELPER_TEXT):
        self.items = parse_items(text)
        self.hitems = parse_items(helpers)
        self.labels = {it[1]: i for i, it in enumerate(self.items) if it[0] == "label"}
        self.hlabels = {it[1]: i for i, it in enumerate(self.hitems) if it[0] == "label"}

    @staticmethod
    def _placeholder(op, operands):
        if op in UNCOND:
            return "nop"
        if op == "jal":
            return "addu ra, zero, zero"
        if op == "jr":
            return "addu zero, %s, zero" % operands[0]
        regs = operands[:-1] if op in COND else operands
        a = regs[0] if regs else "zero"
        b = regs[1] if len(regs) > 1 else "zero"
        return "addu zero, %s, %s" % (a, b)

    def _walk(self, items, labels, start, stop, policy, out, state, helper_dir=None, depth=0):
        """Execute from label `start` until label `stop` (exclusive), or `jr ra` when depth > 0 (return)."""
        i = labels[start] if isinstance(start, str) else start
        while i < len(items):
            it = items[i]
            if it[0] == "label":
                if it[1] == stop:
                    return "stop"
                i += 1
                continue
            _, op, operands, raw = it
            if op in COND | UNCOND | {"jal", "jr"}:
                delay = items[i + 1]
                if delay[0] != "ins":
                    raise ValueError("label in delay slot after " + raw)
                out.append(self._placeholder(op, operands))
                out.append(delay[3])
                if op == "jr":
                    state["taken"] += 1
                    return "ret" if depth > 0 else "end"
                if op == "jal":
                    state["taken"] += 1
                    callee = operands[0]
                    state["calls"].append(callee)
                    direction = "in" if callee in ("DMAIn", "DMAInAsync") else "out" if callee == "DMAOutAsync" else None
                    r = self._walk(self.hitems, self.hlabels, callee, None, policy, out, state,
                                   helper_dir=direction, depth=depth + 1)
                    if r != "ret":
                        raise ValueError("helper %s did not return" % callee)
                    i += 2
                    continue
                target = operands[-1]
                if op in UNCOND:
                    taken = True
                elif target == "DMAIn1":          # bgez t2: reads take it, writes do not (predict_pipe convention)
                    taken = helper_dir == "in"
                elif target in ("DMAExec", "DMAWaitLoop2"):   # DMA_FULL / busy polls: engine idle on the first read
                    taken = False
                elif target in policy:
                    taken = bool(policy[target])
                else:
                    raise KeyError("no policy for branch target " + target)
                if taken:
                    state["taken"] += 1
                    tgt_items, tgt_labels = (self.hitems, self.hlabels) if items is self.hitems else (self.items, self.labels)
                    if tgt_items is not items:
                        raise ValueError("cross-table branch")
                    i = tgt_labels[target]
                else:
                    i += 2
                continue
            out.append(raw)
            i += 1
        return "eof"

    def trace(self, name, start, stop, policy, *, start_after=None, label="SIM-PIPE") -> Path_:
        out, state = [], {"taken": 0, "calls": []}
        s = start
        if start_after:
            lab, bop, breg = start_after
            i = self.labels[lab]
            while not (self.items[i][0] == "ins" and self.items[i][1] == bop and self.items[i][2][0] == breg):
                i += 1
            s = i + 2                                       # skip the branch and its delay slot
        self._walk(self.items, self.labels, s, stop, policy, out, state)
        return cost(name, out, state["taken"], label)


def cost(name, lines, taken, label="SIM-PIPE") -> Path_:
    res = pipe.simulate(pipe.parse_listing("\n".join(lines)))
    return Path_(name, res.cycles + taken, res.instruction_count, taken, label)


# ---------------------------------------------------------------------------------------------------------------
def load_predict_pipe():
    spec = importlib.util.spec_from_file_location("predict_pipe_resid", PREDICT_PIPE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inner_cycles(prog: "Program", macros: dict[str, str], name="inner_4x512MAC") -> Path_:
    """The 4 x 512-MAC inner block (label .. `bnez t6` + delay slot) priced as the stopwatch probe's RESULT.md does."""
    i = prog.labels[".Lbatch_inner_block"] + 1
    lines = []
    while True:
        it = prog.items[i]
        if it[0] == "ins":
            lines.append(it[3])
            if it[1] == "bnez" and it[2][0] == "t6":
                lines.append(prog.items[i + 1][3])
                break
        i += 1
    res = pipe.simulate(pipe.parse_listing("\n".join(lines), macros=macros), repeat=4)
    return Path_(name, res.cycles, res.instruction_count, 3)


def inner_block_cycles(kernel_text: str) -> Path_:
    return inner_cycles(Program(_find_kernel_region(kernel_text)), kernel_macros(kernel_text))


def kernel_paths(text: str | None = None) -> dict[str, Path_]:
    """Dynamic Pipe paths of the production blocks (instruction path only, DMA engine idle at each poll)."""
    text = text if text is not None else KERNEL.read_text()
    prog = Program(_find_kernel_region(text))
    paths: dict[str, Path_] = {}
    for mode, cached in (("cached", True), ("streamed", False)):
        streamed = not cached
        paths["cmd_pro_" + mode] = prog.trace(
            "command prologue (ScaledGemv_Batch .. chunk loop), %s" % mode, "ScaledGemv_Batch", ".Lbatch_chunk_loop",
            {".Lcache_sums_wide": streamed, ".Lcache_input_ready": streamed})
        paths["chunk_pro_" + mode] = prog.trace(
            "chunk prologue (idle poll, zero 8 sqv, params, weight+scale DMA issue), %s" % mode,
            ".Lbatch_chunk_loop", ".Lbatch_group_loop", {".Lbatch_chunk_wait_idle": False, ".Lcache_chunk_ready": streamed})
        for last in (False, True):
            tag = "%s_%s" % (mode, "last" if last else "mid")
            paths["group_pro_" + tag] = prog.trace(
                "group prologue (act load/DMA, idle poll, next-weight prefetch, scale/sum setup), %s %s group" % (mode, tag.split("_")[1]),
                ".Lbatch_group_loop", ".Lbatch_inner_block",
                {".Lcache_group_load": cached, ".Lbatch_group_wait_idle": False, ".Lbatch_no_prefetch": last})
    paths["group_tail_mid"] = prog.trace(
        "group tail, more groups (buffer swap, v1/s6, loop branch taken)", None, ".Lbatch_group_loop",
        {".Lbatch_group_loop": True}, start_after=(".Lbatch_inner_block", "bnez", "t6"))
    paths["group_tail_last_plus_chunk_epi_more"] = prog.trace(
        "group tail (last group, loop not taken) + chunk epilogue (output DMA issue), more chunks", None, ".Lbatch_chunk_loop",
        {".Lbatch_group_loop": False, ".Lbatch_chunk_loop": True}, start_after=(".Lbatch_inner_block", "bnez", "t6"))
    paths["group_tail_last_plus_chunk_epi_final"] = prog.trace(
        "group tail (last) + chunk epilogue + command epilogue (DMAWaitIdle, return), final chunk", None, None,
        {".Lbatch_group_loop": False, ".Lbatch_chunk_loop": False}, start_after=(".Lbatch_inner_block", "bnez", "t6"))
    paths["inner"] = inner_block_cycles(text)
    return paths




# ---------------------------------------------------------------------------------------------------------------
# Probe-tile Pipe pricing (same tracer, same convention) -> per-component remainders of the PHYS-calibrated terms.
PROBE_DIR = ROOT / "benchmarks/n64/rsp_dma_hide_probe"
PROBE_ARMS = ("nodma", "pf8", "pf", "pfact", "pfhide", "pfout8", "prod")


def probe_tile_pipe(arm: str) -> float:
    """Pipe clk per tile of a probe arm, amortised over the 8-tile output period where the arm has one."""
    text = (PROBE_DIR / ("rsp_dma_%s.S" % arm)).read_text()
    prog = Program(text[text.index(".Louter:"):text.index("    break")])
    macros = kernel_macros(text)

    def tile(fire: bool) -> int:
        pol = {".Ldma_wait": False, ".Lskip_out": not fire}
        pre = prog.trace("pre", ".Louter", ".Lbatch_inner_block", pol)
        post = prog.trace("post", None, ".Louter", dict(pol, **{".Louter": True}), start_after=(".Lbatch_inner_block", "bnez", "t6"))
        return pre.cycles + inner_cycles(prog, macros).cycles + post.cycles

    if ".Lskip_out" in prog.labels:
        return (7 * tile(False) + tile(True)) / 8
    return float(tile(True))


def empty_tile_pipe() -> float:
    text = PROBE_EMPTY.read_text()
    prog = Program(text[text.index(".Louter:"):text.index("    break")])
    pre = prog.trace("pre", ".Louter", ".Lbatch_inner_block", {})
    # empty inner: addiu t6,-1 ; bnez t6 ; nop  x4
    res = pipe.simulate(pipe.parse_listing("addiu t6, -1\naddu zero, t6, zero\nnop"), repeat=1)
    inner = 4 * res.cycles + 3                        # 3 taken back-edges, last not taken (predict_pipe convention)
    post = prog.trace("post", None, ".Louter", {".Louter": True}, start_after=(".Lbatch_inner_block", "bnez", "t6"))
    return float(pre.cycles + inner + post.cycles)


# PHYS numbers (console, UNREVIEWED) used only for calibration of Pipe or for post-hoc comparison.
PHYS_STOPWATCH = {"A_tile_clk": 867.96, "E_tile_clk": 58.61, "source": "docs/research_notes/2026-10-24_rsp_stopwatch_physical_v1.md:16-19"}
PHYS_STAGE_CLK_PER_TILE = 1060.815   # SOL5 stage, 120.662 MMAC/s at 62.5 MHz, ROM ebea3564, 10-16 (note 2026-10-24_rsp_stopwatch_physical_v1.md)
PHYS_BLOCKING_COMPOSITE = 138.276    # 129.096 (pfact) + 9.18 (pfout8 - pf), HEUR additive (note rsp_dma_hide_arms_physical_v1.md)
# Median RSP command time (CP0 ticks, submit->wait_end) of the current decoder, Tick calibration "p5_sd8_hold_steady"
# (BROOT/BSESSIONS of freeze_shape), classed by size; recomputed with --recompute-phys. Seen BEFORE the model was built.
PHYS_CMD_TICKS = {"wkwv": 24282.0, "wqwo": 94503.5, "wgwu": 243512.5, "wd": 255492.0, "head": 1480336.0}
PHYS_CMD_SOURCE = "Tick calibrate('p5_sd8_hold_steady', capture_root=BROOT, sessions=BSESSIONS).rsp_ticks, kind 0, 484 commands (4 tokens x 121)"
TICKS_TO_CLK = 4 / 3

# Decoder GEMV shapes (rows, cols); commands per layer. e2e_decoder_v1/e2e_core.h + x5v6 FFN 1344; SOL5 F = 960.
def decoder_shapes(ffn: int) -> dict[str, tuple[int, int]]:
    return {"wq": (512, 512), "wk": (128, 512), "wv": (128, 512), "wo": (512, 512),
            "wg": (ffn, 512), "wu": (ffn, 512), "wd": (512, ffn)}


PHYS_CLASS = {"wq": "wqwo", "wo": "wqwo", "wk": "wkwv", "wv": "wkwv", "wg": "wgwu", "wu": "wgwu", "wd": "wd"}
HEAD_SHAPE = (8192, 512)


@dataclass(frozen=True)
class Heur:
    """Exposed-wait terms the probes did not isolate (ranges, not points)."""
    slope_clk_per_b: tuple = (0.197, 0.208, 0.219)   # 0.219 = 3.5 ns/B (rev4 sweep); 0.197 from CPU-timed 1 KiB 157.9 ticks (rdram answers :38)
    row_2d_clk: tuple = (5.5, 8.5, 14.0)             # per 8 B row of the scale DMA (row-open overhead untested)
    chunk_gap_clk: float = 20.0                      # RSP instructions between the chunk-start DMA issue and the first idle poll
    out_gap_clk: float = 6.0                         # instructions between the output DMA issue and the next idle poll
    out_t_clk: tuple = (25.0, 33.5, 50.0)            # 128 B DMEM->RDRAM write latency (only the read direction is PHYS-derived)


LEVELS = {"lo": 0, "mid": 1, "hi": 2}


def transfer_clk(nbytes: int, t128: float, heur: Heur, level: str) -> float:
    """RSP clk from DMA start to drain for a contiguous read: PHYS-derived 128 B point + HEUR slope to the CPU-timed 1 KiB."""
    return t128 + (nbytes - 128) * heur.slope_clk_per_b[LEVELS[level]]


def remainders(table: dict | None = None):
    """(remainders, probe Pipe clk per tile, Tick params).  remainder = PHYS-calibrated component minus Pipe of the same arm pair."""
    params = dma.fit(table)
    P = {arm: probe_tile_pipe(arm) for arm in PROBE_ARMS}

    def d(a, b):
        return P[a] - P[b]

    rem = {"issue8": params.issue8 - d("pf8", "nodma"), "xfer1k": params.xfer1k - d("pf", "pf8"),
           "act_blocking": params.act_blocking - d("pfact", "pf"), "issue128": params.issue128 - d("pfhide", "pf"),
           "out_per8": params.out_per8 - d("pfout8", "pf")}
    return rem, P, params


@dataclass(frozen=True)
class CommandPrediction:
    shape: tuple
    G: int
    chunks: int
    tiles: int
    cached: bool
    blocks: dict          # name -> (clk per command, label)
    clk: float
    clk_per_tile: float


def predict_command(rows: int, cols: int, paths: dict, rem: dict, heur: Heur, level: str, *, pipe_scale: float = 1.0) -> CommandPrediction:
    if rows % 32 or cols % 64:
        raise ValueError("rows must be a multiple of 32 and cols of 64")
    G, chunks = cols // 64, rows // 32
    cached = G <= 8
    mode = "cached" if cached else "streamed"
    t128 = rem["act_blocking"]
    L = LEVELS[level]
    tile_rem = rem["issue8"] + rem["xfer1k"]            # prefetch event hidden behind a body (as in the probes)
    exposed_w = transfer_clk(1024, t128, heur, level)
    exposed_2d = G * heur.row_2d_clk[L]
    out_exposed = max(0.0, heur.out_t_clk[L] - heur.out_gap_clk)
    gp_mid, gp_last = paths["group_pro_%s_mid" % mode], paths["group_pro_%s_last" % mode]
    b: dict[str, tuple[float, str]] = {}

    def add(name, value, label):
        b[name] = (b.get(name, (0.0, label))[0] + value, label)

    add("command prologue path", paths["cmd_pro_" + mode].cycles * pipe_scale, "SIM-PIPE")
    add("command start: blocking sums DMA (4G B)", transfer_clk(4 * G, t128, heur, level), "HEUR")
    if cached:
        add("command start: blocking activation-cache DMA (128G B)", transfer_clk(128 * G, t128, heur, level), "HEUR")
    for c in range(chunks):
        final = c == chunks - 1
        add("chunk prologue path", paths["chunk_pro_" + mode].cycles * pipe_scale, "SIM-PIPE")
        add("group prologue paths", ((G - 1) * gp_mid.cycles + gp_last.cycles) * pipe_scale, "SIM-PIPE")
        add("inner blocks (4 x 512 MAC)", G * paths["inner"].cycles * pipe_scale, "SIM-PIPE")
        tail = paths["group_tail_last_plus_chunk_epi_final" if final else "group_tail_last_plus_chunk_epi_more"]
        add("group tails + chunk epilogue (output issue path)", ((G - 1) * paths["group_tail_mid"].cycles + tail.cycles) * pipe_scale, "SIM-PIPE")
        add("next-weight prefetch remainder, hidden behind a body (G-1)", (G - 1) * tile_rem, "SIM-TICK-PHYS-CALIBRATED minus SIM-PIPE")
        add("chunk-start weight+scale DMA issue-path remainder (2 issues)", 2 * rem["issue8"], "SIM-TICK-PHYS-CALIBRATED minus SIM-PIPE")
        add("chunk-start exposed wait: 1 KiB weights + 2D scales", max(0.0, exposed_w + exposed_2d - heur.chunk_gap_clk), "HEUR")
        add("output DMA issue remainder", 8 * rem["out_per8"], "SIM-TICK-PHYS-CALIBRATED minus SIM-PIPE")
        add("output exposed wait at next idle poll / final DMAWaitIdle", out_exposed, "HEUR")
        if not cached:
            add("streamed activation DMA remainder (blocking, per group)", G * rem["act_blocking"], "SIM-TICK-PHYS-CALIBRATED minus SIM-PIPE")
    clk = sum(v for v, _ in b.values())
    return CommandPrediction((rows, cols), G, chunks, chunks * G, cached, b, clk, clk / (chunks * G))


def fit_command_overhead(phys=PHYS_CMD_TICKS):
    """Least squares ticks = a + s * chunks over the four G = 8 cached shapes (PHYS, post-hoc)."""
    pts = [(4, phys["wkwv"]), (16, phys["wqwo"]), (42, phys["wgwu"]), (256, phys["head"])]
    n = len(pts)
    sx, sy = sum(x for x, _ in pts), sum(y for _, y in pts)
    sxx, sxy = sum(x * x for x, _ in pts), sum(x * y for x, y in pts)
    s = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - s * sx) / n
    return {"intercept_ticks": a, "slope_ticks_per_chunk": s, "intercept_clk": a * TICKS_TO_CLK,
            "slope_clk_per_chunk": s * TICKS_TO_CLK, "slope_clk_per_tile_G8": s * TICKS_TO_CLK / 8}


def recompute_phys():
    """Re-derive PHYS_CMD_TICKS from the Private captures (needs /Volumes/NVM/Tensor64-Private); not used by default."""
    import statistics
    from .calibration import calibrate
    from .freeze_shape import BROOT, BSESSIONS
    rt = calibrate("p5_sd8_hold_steady", capture_root=BROOT, sessions=BSESSIONS).rsp_ticks
    vals = [v for k, v in rt.items() if (k >> 12) == 0]
    bounds = {"wkwv": (0, 50000), "wqwo": (50000, 150000), "wgwu": (150000, 250000), "wd": (250000, 400000), "head": (400000, 10 ** 9)}
    return {n: statistics.median([v for v in vals if lo <= v < hi]) for n, (lo, hi) in bounds.items()}


def mix_prediction(ffn: int, paths, rem, heur, level, pipe_scale=1.0):
    cmds = {n: predict_command(r, c, paths, rem, heur, level, pipe_scale=pipe_scale) for n, (r, c) in decoder_shapes(ffn).items()}
    tiles = sum(p.tiles for p in cmds.values())
    return cmds, tiles, sum(p.clk for p in cmds.values()) / tiles


def build(table: dict | None = None, phys=PHYS_CMD_TICKS) -> dict:
    heur = Heur()
    paths = kernel_paths()
    rem, P, params = remainders(table)
    E = empty_tile_pipe()
    scale_A = PHYS_STOPWATCH["A_tile_clk"] / P["nodma"]
    scale_E = PHYS_STOPWATCH["E_tile_clk"] / E
    ov = fit_command_overhead(phys)
    ref = predict_command(512, 512, paths, rem, heur, "mid", pipe_scale=scale_A)
    cmd_level = sum(v for k, (v, _) in ref.blocks.items() if k.startswith("command"))
    cpu_ovh = ov["intercept_clk"] - cmd_level          # HEUR split: fitted intercept minus the model's own command-start RSP cost
    out = {"cpu_overhead": {"clk_per_command": cpu_ovh, "fitted_intercept_clk": ov["intercept_clk"], "model_command_start_rsp_clk": cmd_level,
                            "label": "HEUR: PHYS-fit intercept (post-hoc) minus bottom-up command-start RSP cost; CPU submit/rspq/wait latency"},
           "label": "SIM (CPU only); no console run; PHYS comparisons are post-hoc (seen before the model)",
           "pipe_paths": {k: {"cycles": v.cycles, "instructions": v.instructions, "taken": v.taken, "what": v.name} for k, v in paths.items()},
           "probe_pipe_clk_per_tile": P, "probe_empty_pipe_clk": E,
           "pipe_vs_phys": {"A_tile_pipe": P["nodma"], "A_tile_phys": PHYS_STOPWATCH["A_tile_clk"], "scale_A": scale_A,
                            "E_pipe": E, "E_phys": PHYS_STOPWATCH["E_tile_clk"], "scale_E": scale_E},
           "remainders": rem,
           "tick_components": {"issue8": params.issue8, "xfer1k": params.xfer1k, "act_blocking": params.act_blocking,
                               "issue128": params.issue128, "out_per8": params.out_per8},
           "heur": heur.__dict__, "command_overhead_fit": ov}
    shapes = {n: (r, c) for n, (r, c) in {**decoder_shapes(1344), "head": HEAD_SHAPE}.items()}
    table_rows = {}
    for n, (r, c) in shapes.items():
        row = {"shape": [r, c]}
        for scale_name, sc in (("raw", 1.0), ("scaled", scale_A)):
            for lvl in LEVELS:
                p = predict_command(r, c, paths, rem, heur, lvl, pipe_scale=sc)
                row["%s_%s" % (scale_name, lvl)] = round(p.clk_per_tile, 2)
                row["G"], row["chunks"], row["tiles"], row["cached"] = p.G, p.chunks, p.tiles, p.cached
        mid = predict_command(r, c, paths, rem, heur, "mid", pipe_scale=scale_A)
        row["blocks_scaled_mid_clk_per_command"] = {k: [round(v, 1), lab] for k, (v, lab) in mid.blocks.items()}
        cls = PHYS_CLASS.get(n, "head")
        phys_clk_tile = phys[cls] * TICKS_TO_CLK / row["tiles"]
        row["phys_clk_per_tile_incl_cpu_overhead"] = round(phys_clk_tile, 2)
        row["model_scaled_mid_plus_cpu_overhead"] = round((mid.clk + cpu_ovh) / row["tiles"], 2)
        table_rows[n] = row
    out["shapes"] = table_rows
    mixes = {}
    for name, ffn, phys_target in (("x5v6 decoder (ffn 1344)", 1344, 983.03), ("SOL5 stage mix (ffn 960)", 960, PHYS_STAGE_CLK_PER_TILE)):
        mixes[name] = {"phys_target_clk_per_tile": phys_target}
        for scale_name, sc in (("raw", 1.0), ("scaled", scale_A)):
            for lvl in LEVELS:
                cmds, tiles, mean = mix_prediction(ffn, paths, rem, heur, lvl, sc)
                mixes[name]["%s_%s_rsp_only" % (scale_name, lvl)] = round(mean, 2)
                mixes[name]["%s_%s_plus_cpu_overhead" % (scale_name, lvl)] = round(mean + 7 * cpu_ovh / tiles, 2)
                mixes[name]["tiles_per_layer"] = tiles
    out["mixes"] = mixes
    comp_async = PHYS_STOPWATCH["A_tile_clk"] + 118.032
    comp_block = PHYS_STOPWATCH["A_tile_clk"] + PHYS_BLOCKING_COMPOSITE
    for row in out["shapes"].values():       # predicted per-shape gap to the RSP-only async composite (the quantity the 55-76 residual is measured against)
        row["pred_residual_vs_async_composite"] = round(row["model_scaled_mid_plus_cpu_overhead"] - comp_async, 2)
    sol5 = mixes["SOL5 stage mix (ffn 960)"]
    out["residual_frame"] = {"stage_clk_per_tile": PHYS_STAGE_CLK_PER_TILE, "composite_async_activation": comp_async,
                             "composite_blocking_activation": comp_block,
                             "residual_vs_async": PHYS_STAGE_CLK_PER_TILE - comp_async,
                             "residual_vs_blocking": PHYS_STAGE_CLK_PER_TILE - comp_block}
    expl = {}
    for key in ("scaled_mid_rsp_only", "scaled_mid_plus_cpu_overhead", "raw_mid_plus_cpu_overhead"):
        for fname, comp, resid in (("async", comp_async, out["residual_frame"]["residual_vs_async"]),
                                   ("blocking", comp_block, out["residual_frame"]["residual_vs_blocking"])):
            expl["%s vs %s composite" % (key, fname)] = {"model": sol5[key], "model_minus_composite": round(sol5[key] - comp, 2),
                                                           "share_of_residual_explained": round((sol5[key] - comp) / resid, 3)}
    out["explained"] = expl
    return out


def print_report(r: dict) -> None:
    pv = r["pipe_vs_phys"]
    print("== Inputs and labels ==")
    print("SIM-PIPE   production paths (DMA engine idle at each poll; branch placeholders + 1 bubble per taken transfer):")
    for k, v in r["pipe_paths"].items():
        print("   %-40s %5d clk %4d instr %2d taken   %s" % (k, v["cycles"], v["instructions"], v["taken"], v["what"]))
    print("SIM-PIPE   probe tiles (same tracer, probe .S sources), clk/tile:", {k: round(v, 2) for k, v in r["probe_pipe_clk_per_tile"].items()})
    print("PHYS vs Pipe: stopwatch A tile %.2f (Pipe %.2f, scale %.4f); E %.2f (Pipe %.2f, scale %.4f)" % (
        pv["A_tile_phys"], pv["A_tile_pipe"], pv["scale_A"], pv["E_phys"], pv["E_pipe"], pv["scale_E"]))
    print("SIM-TICK-PHYS-CALIBRATED components (clk/tile above nodma):", {k: round(v, 2) for k, v in r["tick_components"].items()})
    print("SIM-TICK-PHYS-CALIBRATED minus SIM-PIPE remainders (clk per event-tile):", {k: round(v, 2) for k, v in r["remainders"].items()})
    print("HEUR ranges:", r["heur"])
    ov = r["command_overhead_fit"]
    print("HEUR cpu overhead per command: %.0f clk (fitted intercept %.0f minus model command-start RSP cost %.0f)" % (
        r["cpu_overhead"]["clk_per_command"], r["cpu_overhead"]["fitted_intercept_clk"], r["cpu_overhead"]["model_command_start_rsp_clk"]))
    print("PHYS fit over G=8 cached commands (post-hoc): intercept %.0f ticks = %.0f clk/command; slope %.1f clk/chunk = %.1f clk/tile" % (
        ov["intercept_ticks"], ov["intercept_clk"], ov["slope_clk_per_chunk"], ov["slope_clk_per_tile_G8"]))
    print("\n== Per-shape model, clk/tile (raw Pipe | Pipe x scale_A [HEUR]; lo-mid-hi = HEUR range) ==")
    print("%-5s %-10s %-3s %-4s %-6s | %-20s | %-20s | %-9s | %-9s | %-9s | %-8s" % (
        "shape", "rows x K", "G", "chks", "mode", "raw lo/mid/hi", "scaled lo/mid/hi", "+cpu ovh", "PHYS", "mid - PHYS", "pred gap"))
    for n, row in r["shapes"].items():
        phys = row["phys_clk_per_tile_incl_cpu_overhead"]
        print("%-5s %-10s %-3d %-4d %-6s | %7.1f %6.1f %6.1f | %7.1f %6.1f %6.1f | %9.1f | %9.1f | %+9.1f | %+8.1f" % (
            n, "%dx%d" % tuple(row["shape"]), row["G"], row["chunks"], "cached" if row["cached"] else "stream",
            row["raw_lo"], row["raw_mid"], row["raw_hi"], row["scaled_lo"], row["scaled_mid"], row["scaled_hi"],
            row["model_scaled_mid_plus_cpu_overhead"], phys, row["model_scaled_mid_plus_cpu_overhead"] - phys, row["pred_residual_vs_async_composite"]))
    print("pred gap = model (scaled Pipe, mid HEUR, + CPU command overhead) minus the RSP-only async composite %.1f clk/tile; the measured SOL5 stage gap is %+.1f" % (
        r["residual_frame"]["composite_async_activation"], r["residual_frame"]["residual_vs_async"]))
    print("\n== Per-block clk per command, scaled Pipe, mid HEUR, per shape ==")
    for n, row in r["shapes"].items():
        tiles = row["tiles"]
        print("-- %s (%dx%d, %d tiles)" % (n, row["shape"][0], row["shape"][1], tiles))
        for name, (v, lab) in row["blocks_scaled_mid_clk_per_command"].items():
            print("     %-66s %9.1f clk = %7.2f clk/tile  [%s]" % (name, v, v / tiles, lab))
    print("\n== Mixes (tile-weighted over one layer's seven commands) ==")
    for name, m in r["mixes"].items():
        print("%s: %d tiles/layer; PHYS target %.2f" % (name, m["tiles_per_layer"], m["phys_target_clk_per_tile"]))
        for k in ("raw_mid_rsp_only", "scaled_lo_rsp_only", "scaled_mid_rsp_only", "scaled_hi_rsp_only", "scaled_mid_plus_cpu_overhead", "raw_mid_plus_cpu_overhead"):
            print("     %-34s %8.2f" % (k, m[k]))
    f = r["residual_frame"]
    print("\n== The 55-76 clk/tile residual ==")
    print("stage %.1f; composite (A %.2f + prod 118.03) = %.2f -> residual %.1f; blocking composite %.2f -> residual %.1f" % (
        f["stage_clk_per_tile"], PHYS_STOPWATCH["A_tile_clk"], f["composite_async_activation"], f["residual_vs_async"],
        f["composite_blocking_activation"], f["residual_vs_blocking"]))
    for k, v in r["explained"].items():
        print("   %-58s model %.2f  model-composite %+.2f  share of residual explained %+.0f%%" % (
            k, v["model"], v["model_minus_composite"], 100 * v["share_of_residual_explained"]))


def explained_summary(r: dict) -> str:
    f, e = r["residual_frame"], r["explained"]
    a = e["scaled_mid_rsp_only vs async composite"]["share_of_residual_explained"]
    b = e["scaled_mid_plus_cpu_overhead vs async composite"]["share_of_residual_explained"]
    c = e["scaled_mid_plus_cpu_overhead vs blocking composite"]["share_of_residual_explained"]
    left = f["residual_vs_async"] * (1 - b)
    return ("SUMMARY: the kernel's outside-loop blocks explain %.0f%% (RSP only) to %.0f%% (with CPU command overhead) of the %.1f clk/tile gap "
            "to the async-activation composite and %.0f%% of the %.1f gap to the blocking composite; about %.0f clk/tile stay unexplained "
            "and are not in these blocks; consistent with a stage-scope difference (HEUR, untested), because the same kernel measures %.0f clk/tile per command in the current decoder."
            % (100 * a, 100 * b, f["residual_vs_async"], 100 * c, f["residual_vs_blocking"], left, r["mixes"]["x5v6 decoder (ffn 1344)"]["phys_target_clk_per_tile"]))


def _fit_line(xs, ys):
    n = len(xs)
    sx, sy = sum(xs), sum(ys)
    sxx, sxy = sum(x * x for x in xs), sum(x * y for x, y in zip(xs, ys))
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    return slope, (sy - slope * sx) / n


def arm_predictions() -> dict:
    """Console-follow-on probe predictions, computed from the model before any console run (SIM + HEUR; nothing PHYS-new).

    Arm C: real ScaledGemv_Batch commands at a fixed tile count T, group count G varied (chunks = T / G).  The command count and
    CPU/rspq overhead are constant across G, so differences between G cancel them: the slope of command clk vs chunks is the
    apparent per-chunk cost c, the remainder per tile is the per-group cost a.
    Arm D: RSP-only blocking DMA micro-arms; predicted exposed time = PHYS issue path + HEUR transfer (lo/mid/hi).
    """
    heur, paths = Heur(), kernel_paths()
    rem, P, params = remainders()
    sc = PHYS_STOPWATCH["A_tile_clk"] / P["nodma"]
    out: dict = {"label": "SIM-PIPE + SIM-TICK-PHYS-CALIBRATED + HEUR; written before any console run of these arms"}

    def sweep(Gs, T):
        pts = []
        for G in Gs:
            rows, cols = 32 * T // G, 64 * G
            ps = {lvl: predict_command(rows, cols, paths, rem, heur, lvl, pipe_scale=sc) for lvl in LEVELS}
            pts.append({"G": G, "rows": rows, "cols": cols, "chunks": ps["mid"].chunks, "tiles": T, "cached": ps["mid"].cached,
                        "clk_per_command": {l: round(p.clk, 1) for l, p in ps.items()},
                        "clk_per_tile": {l: round(p.clk_per_tile, 2) for l, p in ps.items()}})
        c, base = _fit_line([p["chunks"] for p in pts], [p["clk_per_command"]["mid"] for p in pts])
        c_lvl = {l: round(_fit_line([p["chunks"] for p in pts], [p["clk_per_command"][l] for p in pts])[0], 1) for l in LEVELS}
        return {"T": T, "points": pts, "apparent_chunk_cost_clk": round(c, 1), "apparent_chunk_cost_lo_mid_hi_clk": c_lvl,
                "apparent_per_group_cost_clk": round(base / T, 2)}

    out["arm_C_cached"] = sweep((1, 2, 4, 8), 256)
    out["arm_C_streamed"] = sweep((9, 12, 16, 21), 1008)
    ac, as_ = out["arm_C_cached"]["apparent_per_group_cost_clk"], out["arm_C_streamed"]["apparent_per_group_cost_clk"]
    out["arm_C_streamed_minus_cached_per_group_clk"] = round(as_ - ac, 2)
    # Chunk-start wait implied if the PHYS G=8 slope (962.8) were pure kernel: needs the model asymptote at G=8.
    asym = predict_command(8192, 512, paths, rem, heur, "mid", pipe_scale=sc)
    w_mid = transfer_clk(1024, rem["act_blocking"], heur, "mid") + 8 * heur.row_2d_clk[1] - heur.chunk_gap_clk
    slope_phys = fit_command_overhead()["slope_clk_per_tile_G8"]
    out["chunk_start_wait"] = {"model_mid_clk_per_chunk": round(w_mid, 1), "model_G8_asymptote_clk_per_tile": round(asym.clk_per_tile, 2),
                               "phys_G8_slope_clk_per_tile_post_hoc": round(slope_phys, 2),
                               "wait_implied_by_phys_slope_clk_per_chunk": round(w_mid - 8 * (asym.clk_per_tile - slope_phys), 1)}
    out["chunk_start_wait"]["apparent_chunk_cost_if_phys_slope_implied_clk"] = round(
        out["arm_C_cached"]["apparent_chunk_cost_clk"] - (w_mid - out["chunk_start_wait"]["wait_implied_by_phys_slope_clk_per_chunk"]), 1)
    iss = params.issue8
    xfer = lambda n, l: transfer_clk(n, rem["act_blocking"], heur, l)
    out["arm_D"] = {
        "D1_blocking_1KiB_read_delta_vs_nodma": {l: round(iss + xfer(1024, l), 1) for l in LEVELS},
        "D2a_blocking_2D_scale_read_8_rows_exposed": {l: round(8 * heur.row_2d_clk[i], 1) for l, i in LEVELS.items()},
        "D2b_blocking_2D_scale_read_21_rows_exposed": {l: round(21 * heur.row_2d_clk[i], 1) for l, i in LEVELS.items()},
        "D3_blocking_128B_write_exposed": {l: round(heur.out_t_clk[i] - heur.out_gap_clk, 1) for l, i in LEVELS.items()},
        "labels": "D1 = SIM-TICK-PHYS-CALIBRATED issue8 (pf8 arm) + HEUR transfer; D2, D3 = HEUR only (never isolated on the console)"}
    shapes960 = decoder_shapes(960)
    tiles960 = {n: (rr // 32) * (cc // 64) for n, (rr, cc) in shapes960.items()}
    per_tile = {n: PHYS_CMD_TICKS[PHYS_CLASS[n]] * TICKS_TO_CLK / ((dr // 32) * (dc // 64)) for n, (dr, dc) in decoder_shapes(1344).items()}
    mix = sum(tiles960[n] * per_tile[n] for n in tiles960) / sum(tiles960.values())
    out["arm_S_scope"] = {"phys_per_command_mix_ffn960_clk_per_tile": round(mix, 1), "stage_clk_per_tile": PHYS_STAGE_CLK_PER_TILE,
                          "outside_command_clk_per_tile_if_scope": round(PHYS_STAGE_CLK_PER_TILE - mix, 1),
                          "label": "PHYS (x5v6 per-command submit-to-end classes, post-hoc) re-weighted to the SOL5 shape mix; wd class per-tile applied to K=960"}
    out["arm_P_placement"] = {"predicted_abs_spread_clk_per_tile_max": 4.0,
                              "label": "HEUR: the six old arms moved up to 4 clk between the 10-24 ROMs with unchanged source"}
    return out


def print_arms(a: dict) -> None:
    print("== Probe-arm predictions (%s) ==" % a["label"])
    for key in ("arm_C_cached", "arm_C_streamed"):
        v = a[key]
        print("\n-- %s: fixed T=%d tiles, G varied; clk per command lo/mid/hi (clk/tile mid)" % (key, v["T"]))
        for p in v["points"]:
            cl = p["clk_per_command"]
            print("   G=%-2d rows=%-5d K=%-5d chunks=%-4d %-8s %10.0f %10.0f %10.0f   (%.2f clk/tile)" % (
                p["G"], p["rows"], p["cols"], p["chunks"], "cached" if p["cached"] else "streamed", cl["lo"], cl["mid"], cl["hi"], p["clk_per_tile"]["mid"]))
        cl = v["apparent_chunk_cost_lo_mid_hi_clk"]
        print("   apparent per-chunk cost c = %.1f clk (lo %.1f / hi %.1f); per-group cost a = %.2f clk/group" % (
            v["apparent_chunk_cost_clk"], cl["lo"], cl["hi"], v["apparent_per_group_cost_clk"]))
    print("\nstreamed minus cached per-group cost: %.2f clk (activation transfer 68.48 PHYS + Pipe path difference)" % a["arm_C_streamed_minus_cached_per_group_clk"])
    w = a["chunk_start_wait"]
    print("chunk-start exposed wait: model mid %.1f clk/chunk; PHYS G=8 slope (post-hoc) %.1f vs model asymptote %.1f clk/tile => the slope implies %.1f clk/chunk" % (
        w["model_mid_clk_per_chunk"], w["phys_G8_slope_clk_per_tile_post_hoc"], w["model_G8_asymptote_clk_per_tile"], w["wait_implied_by_phys_slope_clk_per_chunk"]))
    print("rival prediction if the PHYS slope is right: apparent per-chunk cost c = %.1f clk (model: %.1f)" % (
        w["apparent_chunk_cost_if_phys_slope_implied_clk"], a["arm_C_cached"]["apparent_chunk_cost_clk"]))
    print("\n-- arm D (RSP-only blocking DMA micro-arms), exposed clk lo/mid/hi")
    for k, v in a["arm_D"].items():
        if isinstance(v, dict):
            print("   %-46s %7.1f %7.1f %7.1f" % (k, v["lo"], v["mid"], v["hi"]))
    print("   " + a["arm_D"]["labels"])
    sc_ = a["arm_S_scope"]
    print("\narm S (scope): per-command submit-to-end mix at SOL5 shapes %.1f clk/tile vs stage %.1f => %.1f clk/tile would sit outside the commands (%s)" % (
        sc_["phys_per_command_mix_ffn960_clk_per_tile"], sc_["stage_clk_per_tile"], sc_["outside_command_clk_per_tile_if_scope"], sc_["label"]))
    print("\narm P (RDRAM placement): |spread| <= %.0f clk/tile across placements (%s)" % (
        a["arm_P_placement"]["predicted_abs_spread_clk_per_tile_max"], a["arm_P_placement"]["label"]))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--arms" in argv:
        a = arm_predictions()
        print(json.dumps(a, indent=1, default=str)) if "--json" in argv else print_arms(a)
        return 0
    phys = recompute_phys() if "--recompute-phys" in argv else PHYS_CMD_TICKS
    r = build(phys=phys)
    if "--json" in argv:
        print(json.dumps(r, indent=1, default=str))
    else:
        print_report(r)
        print(explained_summary(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
