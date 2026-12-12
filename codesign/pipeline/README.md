# Tick instruction timing libraries

**SIM / UNCLEAN**, opt-in and uncalibrated. These libraries do not change Tick's
fitted event/stage predictor. `CPUInstruction` describes an executed CPU trace;
`RSPInstruction` attaches PCs, resolved DMEM addresses and taken-branch flags to
the existing strict RSP instruction parser. Neither computes vector values or
reproduces the Q6 wrong-value failure. No GPU, console, ROM build or Ares run is
needed to use or test them.

```python
from codesign.pipeline.cpu import CPUInstruction, simulate_cpu
result = simulate_cpu([
    CPUInstruction(0x80001000, "load", writes=("t0",), address=0x80002000),
    CPUInstruction(0x80001004, reads=("t0",), writes=("t1",)),
])
print(result.cycles, result.counters, result.occupancy)
```

CPU stage order is IC/RF/EX/DC/WB. ALU EX forwarding, load DC forwarding,
multi-cycle global holds, blocking direct-mapped I/D caches, dirty replacement,
cache writeback/invalidation and uncached accesses are explicit. A single FIFO
memory service port serializes fills/writebacks, with DC priority on simultaneous
requests. This is a **planning arbitration policy**, not measured PI/SP/RI
arbitration. I-cache misses are detected/held in RF. No exceptions, speculative
wrong-path fills, virtual-to-physical translation, aliases or FPU opcode decoder
are implemented. COP1 EX occupancy must be supplied explicitly. Branch traces
must contain executed delay slots and omit annulled likely slots; the model
validates this, but does not charge speculative/annul recovery bubbles.

The RSP model issues adjacent hazard-free SU/VU pairs in order. Vector memory
operations and COP2 moves use SU; GPR/vector results use documented interlocks.
Taken branches add one bubble, delay slots single issue, and an unaligned target
entry single issues. `hazard_check()` reports **uncertain ACC/flag distances** at
the point and high prior settings. It does not label documented register stalls
as no-interlock corruption. Whole-vector/whole-ACC tracking is conservative;
partial lanes and accumulator slices need a final-ELF decoder before scheduling
production kernels. Unsupported reciprocal opcodes fail closed.

DMEM addresses and transfer widths are explicit. Optional single-port IMEM/DMEM
busy windows model externally supplied DMA occupancy. Two-bank and unaligned
access penalties default to zero and are clearly marked **hypotheses**. There is
no calibrated DMEM bank map, per-opcode lane transfer model, DMA completion/data
visibility model or PI/SP/RDRAM arbitration. IMEM is limited to 4096 bytes; every
DMEM input address must already be wrapped to 12 bits. Native alignment-dependent
LQV/LRV and transpose semantics are not emulated.

Every parameter in `parameters.py` has a source, point and prior range. Exact
vendor relationships have singleton ranges; unmeasured system timings have
explicit sensitivity ranges, **not confidence intervals**. Fixed stage geometry,
cache geometry, issue width and architectural memory sizes are documented rules,
not timing fit parameters. `probe_trace.py` expands only the existing INT4 probe's
restricted scalar control flow and one-word pseudos; its hashes must be bound to
the actual capture before any PHYS score is accepted.

HOST tests use the existing predictor environment (Python with SimPy/pytest):

```
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026/bin/python -m pytest -q codesign/pipeline/test_pipeline.py
```

After SCO-145 research landed, CPU MULT/DMULT/DIV/DDIV durations use total EX
occupancy5/8/37/69 (extra global hold4/7/36/68), rather than adding another base
issue cycle. The archived five-case score uses the earlier frozen code; its
five RSP cases do not exercise the CPU model. ERET restart timing remains a
prior, and its current range0..8 corrects the initial freeze's overconfident
singleton. The VCC forwarding locator is SGI p72. No scored timing was fitted.

`simulate_rsp(..., pairing="ares_registers_v1")` exposes the research-derived
directional write/read-write predicate and group-wide readiness stall. The
default `conservative_v1` retains the original freeze's stronger WAR exclusion
and first-ready issue behavior. The new named profile has HOST tests only; it
has not been re-scored as a fresh holdout. It does not port raw VNOP/single-lane
false-dependency fields, and it refuses transpose opcodes until their register-
group masks have an exact decoder. Neither profile proves retail silicon rules.

`simulate_rsp(..., pairing="ares_registers_v2")` is an opt-in profile
calibrated from `[MEASURED-PHYS]` SC64 console captures (`run_20261116_1` and
`run_20261116_2`, strict `verify_capture.py` PASS, ROM
`t64_rsp_pairing_ident_probe.z64` sha256
`ba904c0b29978fa87f0743c4ba38a0f62506b0423e8ada422235e4b386c6ad88`). It matches
`ares_registers_v1` except `nxt.op == "ctc2"` also checks WAR (`nxt.writes &
op.reads`), preventing `vmrg`+`ctc2` `VCC` WAR from pairing while keeping
`cfc2`+`vadd` `VCO` WAR pairing. On the frozen physical screen (152 priced
cases), `ares_registers_v2` reduces contradictions from 17 to 16 on run 1 and
from 14 to 13 on run 2.

Residuals: uncalibrated timings and initial state; conservative dependency
granularity; no numerical oracle; no cache coherence oracle; no functional DMA,
TLB, exceptions, refresh or VI/AI/DP contention; no whole-token prediction.
No model-training data is used and no clean-data claim is made.
# Recurrent INT8 issue expansion

`python3 -m codesign.pipeline.recurrent_hot_loop` expands the 128-column
CEIL RSP hot strip from the checked-in probe source. It binds the result to
that source's SHA-256 and reports dual issue, explicit load addresses, and the
static SU/VU lower bound. Add `--trace` for the issue list. Command issue
register traffic, DMA, mailbox waits, CPU and PI belong in the event graph,
not in the standalone hot-strip price. This is an uncalibrated SIM result.
The historical general stopwatch verdict in
`docs/research_notes/2026-10-29_tick_pipeline_score_v1.json` remains FAIL.
