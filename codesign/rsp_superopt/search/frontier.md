# T-23 RSP schedule frontier

Five default-off, bit-exact schedule permutations reduce Ares tile cycles from
823 to 803: **2.430% fewer cycles**, or **2.491% more MACs per emulator cycle**.
No production kernel is changed or promoted. HOST / EMULATOR / SIM evidence,
**UNCLEAN**; no console, SC64, GPU, WRX80 or external-network operation.

All rows are complete 32-row × 64-column, 2,048-MAC tiles: four 218-instruction
iterations. Clocks are the pinned Ares profiler engine's triple units divided
by three. Prelude, dispatch and DMA are excluded. A common taken-branch harness
prevents a prelude/loop pair from escaping per-PC attribution. Data-dependent
outputs are checked on actual initialized tiles; these are not empty timing loops.

| Schedule | Corrected Pipe cycles | Ares cycles | Ares dual slots | Ares stalls (SU / VU / load-store / branch) | Overlay IMEM |
|---|---:|---:|---:|---|---:|
| baseline | 835 | 823 | 92 | 0 / 36 / 4 / 3 | 3664 B |
| w1 | 803 | 803 | 120 | 0 / 48 / 0 / 3 | 3664 B |
| w2 | 803 | 803 | 120 | 0 / 48 / 0 / 3 | 3664 B |
| w3 | 803 | 803 | 120 | 0 / 48 / 0 / 3 | 3664 B |
| w4 | 803 | 803 | 120 | 0 / 48 / 0 / 3 | 3664 B |
| w5 | 803 | 803 | 120 | 0 / 48 / 0 / 3 | 3664 B |

The corrected model also reports every stall cause in `summary.json`; w1 has
36 vector RAW + 3 branch stalls, 108 dual slots. Ares has a different pairing
stream and therefore different stalls even when totals tie. More dual slots
alone is not the optimization objective.

## Search and verification

Four final reproducible lanes used seeds 2305 (unroll 1/2/4, corrected
objective) and 2306 (unroll 1, joint objective), 80,000 proposals,
61,930 per-lane distinct static-approved schedules, zero static rejections
after constrained generation, and zero one-tile profiled DMEM mismatches.
The static acceptance rate is 100%; it reflects dependency-preserving generation.
It is not the success rate of arbitrary instruction mutations. The five retained
finalists each pass the unmodified `rsp_equiv` static layer and all **10,059**
tiles on both the interpreter and pinned Ares engine against both C references.
Each also passes the same 10,059 output/guard checks with Ares dual issue enabled;
its timing counters are constant across the corpus. Full-finalist acceptance: 5/5.

An independent 32,000-proposal replay of seed 2306 reproduced all five exact
instruction-word hashes and the static acceptance count.

The earliest uncached discovery run is retained separately and excluded from
those four-lane counts; its schedules are reproduced by the cached final run.
Memoization changes only the immutable reference graph, not `static_check`.
No arithmetic instructions are added or removed in the retained winners.
Global bijective register renaming preserves this graph and cannot improve its
bound. The baseline contains no scalar MOVE instruction to remove.

## Lower bound and the 5% criterion

The verifier's `baseline.json` gives SU=34, VU=184 and critical path=177 **unit
instructions** per iteration. Thus max(SU,VU,CP)=184, or **736 per tile**; this
loose issue bound leaves 10.57% versus Ares and cannot by itself justify stopping.

`bound.py` adds mandatory vector RAW latency 4, scalar-load RAW latency 3,
scalar bypass/ACC/flag dependency latency 1, same-unit issue exclusion, the
terminal branch/delay fence, and taken-backedge bubbles. The replayable weighted
path has **198 cycles per iteration**, hence **795 per tile**. A schedule must
respect every edge on that witness, so it cannot beat that floor inside the
verifier's permutation/global-rename domain. This leaves at most **3.402%**
versus 823, below 5%; w1 is only 8 cycles (0.996%) above the floor.

This is a **conditional model proof**, not a proof about all equivalent RSP
programs or physical silicon. Local SSA renaming, arithmetic rewrites and
cross-branch modulo scheduling require a richer proof domain. No universal
under-5% claim is made for those transformations.

The bounded cross-iteration search also explored ×2 and ×4 CFG expansions,
preserving each removed branch's delay instruction and the ABI's fixed t6=4.
Their best screened Ares results were 797 and 799 cycles. The **whole existing
two-command overlay** uses 3,664/4,096 bytes; ×2 requires 4,528 bytes (432 over)
and ×4 requires 6,264 bytes (2,168 over), as confirmed by the actual RSP linker.
They are rejected and are not delivered as bit-exact winners. Their weighted
floors are 783 and 777; ×4 would leave over 5% if the overlay were redesigned.
The isolated-loop harness fitting in IMEM is insufficient. Retaining both
production commands is the default; splitting/removing an overlay is outside
this delivered schedule patch.

## Pairing corrections and provenance

`event_sim/rsp_pipe.py` has the parser/latencies but no named pairing profile.
`codesign/pipeline/rsp.py::simulate_rsp` owns `ares_registers_v1`. The local
`model.py` reuses the former parser/latencies and implements the latter's
in-order group-wait rule with explicit physical vetoes. CTC2/CFC2 cannot pair;
MTC2/LQV vector WAW cannot pair in either order; carry/flag operations earn no
pair; VU+VU cannot pair. The flag veto is deliberately broad. Six focused
tests cover those classes, the bound witness and the real-tile Ares baseline.

SCO-211 evidence: `benchmarks/n64/tick_probe_score_20261029.json`,
`rsp_pairing_probe.family_scores.ares_registers_v1` and `.verification`.
The contradicted families are rejection evidence, not calibration of every
remaining pair. The old 827-cycle hand-ranking used the conservative event_sim
policy. Current named-profile baseline is 823; the explicit physical-veto
baseline is 835. Both current baselines were regenerated, not silently mixed.

The native profile adapter links T-22's existing Ares archive without rebuilding
or modifying shared Ares. Its build receipt pins archive, source, compiler argv,
CPU and output hashes. Host: Apple M2 Ultra/arm64; Apple Clang 21 with
`-O3 -mcpu=native -Wl,-dead_strip`. Functional verification uses the original
T-22 bridge and references. Final whole-overlay RSP ELF text contains each
candidate's exact instruction words once; all five disabled patches reproduce
the baseline text byte for byte. Only `search/` paths are committed.

## T-20 and T-24 handoff

T-20 consumes `winners/w1.json` / `w1.inc`; use **803 Ares cycles per 2,048 MACs**
or **803 corrected Pipe cycles** for the matching inner body. Do not scale whole
command, DMA, dispatch or model latency by this ratio. w1 hoists scale extraction
and pointer preparation into independent VU intervals, preserving ACC/flags,
prefetch addresses, stores, branch and delay slot. The exact word order is the
handoff; T-20 need not repeat the scheduling search.

Apply one `wN.patch` to the pinned kernel and define `T64_RSP_SUPEROPT=N` to opt
in. Each patch is independent; do not stack the five patches. Undefined/zero
retains baseline behavior. `spotcheck.json` drafts top-two A/B/A comparisons for
T-24; it does not authorize or execute a physical run. Physical speed and
byte identity remain unmeasured. Do not translate this gain into a physical
MMAC/s claim or compare this body counter directly with 120.662 MMAC/s.

## Evidence and residuals

Compact final records: `summary.json`, `winners/*.json`, `bound.json` (weighted
path witness), `spotcheck.json`. Reproduction commands are in `README.md`.
Private full candidate orders, per-PC profiles, verifier reports, native
libraries, whole-overlay ELFs, linker failures and manifest live at
`/Volumes/NVM/Tensor64-Private/rsp-superopt/T-23/`.

Residuals: finite functional corpus; uncalibrated pair/ACC/flag timing; a model
bound restricted to its stated graph domain; no full-command or physical gain;
no generalized local-renaming/rewrite proof; rejected unrolls exceed current
whole-overlay IMEM. No training, lockbox scoring or clean-data claim.
