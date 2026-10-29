# ANALYTIC / SIM / HOST — frozen pairing experiment, UNCLEAN

HOST: This preregistration and `predictions.frozen.json` must be committed before
this ROM is ever executed, including in an emulator. No ROM or capture is run or
opened by the freeze command. The build receipt records the freeze commit and
verifies its bytes from Git. Never overwrite a freeze; a changed experiment needs
a distinct preregistration and build identity before any subsequent execution.
There is no independent review.

ANALYTIC: The question is which adjacent scalar-unit (SU) and vector-unit (VU)
instructions can share an issue group, and which operand distances insert
interlocks. The secondary question is whether unchanged instruction streams
show reproducible address-dependent residuals in the RSP's 4 KiB data memory
(DMEM). Instruction memory (IMEM) is 4 KiB and is populated before timing.

HOST: `gen_cases.py` fixes seed `0x19164a27`, seven repetitions, Fisher–Yates
case order with xorshift32, and independently randomized adjacent case/null
order. `case_list.json` contains the exact orders, raw-image hashes, body PCs,
retired instruction counts and expected whole-DMEM output hashes. Each image is
exactly 4096 bytes. Both roles use an identical deterministic prologue and output
epilogue. The null's body consists solely of NOPs and equals the target's
**retired dynamic body-word count**, including all short-loop trips. The loop
therefore has a compact static body while its NOP control is unrolled. Padding
after BREAK keeps static image lengths equal. This distinction must not be
silently described as equal static body lengths.

HOST: Functional expected values come from our tiny sequential final-word RSP
interpreter (`oracle.py`), not Tick and not an Ares run. All scalar and vector
registers, vector flags, all three accumulator slices, mutated DMEM and guards
are covered by the final 4096-byte FNV-1a hash; expected SHA-256 is also preserved
on the host. Reciprocal cases intentionally use only the zero-input special
value. No general reciprocal, inverse-square-root or pipeline correctness is
claimed. A hash match is weaker than a complete byte comparison.

SIM: Numeric projections are generated from the current, unmodified
`codesign/pipeline/rsp.py`, `parameters.py` and `event_sim/rsp_pipe.py` with all
source hashes recorded. Both `conservative_v1` and `ares_registers_v1` are
frozen. Dynamic PCs, branch outcomes and effective DMEM addresses come from the
functional trace. Whole-register metadata is used for instructions absent from
Tick's textual parser. Tick lacks raw fake fields, lane masks and divider-state
timing; those projections are explicitly incomplete. Transpose is refused by
the Ares profile and stays unmodelled. Do not interpret a missing prediction as
zero cost. The fixed output prologue contains a zero-input reciprocal reset;
its unmodelled cost is common to both roles.

ANALYTIC: A nominal RSP clock corresponds to 3/4 CPU CP0 Count ticks. The JSON
stores that rational conversion of issue-clock differences, not a calibrated
prediction of CPU-observed end-to-end latency. Common setup/output code is
included in each simulated trace. There is no GPU, training, model-quality,
speed or fit claim; no training/teacher/lockbox data is used.

ANALYTIC: The source rules and falsifying observations are fixed as follows.

| Rule / cases | Hypothesis and observation that would falsify it |
|---|---|
| R02; `pair_*`, `same_unit_*` | One SU plus one VU may pair; vector memory and COP2 moves use SU. A repeatable issue slope matching two singles for predicted independent pairs, or pairing-equivalent slope for SU-only/VU-only controls after accounting for their readiness stalls, contradicts the classification. Both orders are tested. |
| R03; `vector_*` | First vector writes conflict with second reads/writes. Reverse WAR may pair under the directional profile; WAW remains forbidden. A repeatable equal cost for directional and conservative conflict cases where the frozen projections differ contradicts the distinguishing directional hypothesis. Evaluate whole-stream issue counts: pairs can straddle adjacent packets. |
| R04; `control_*` | Directional control-register conflicts matter; disjoint VCE is a control. A reproducible absence of the predicted VCO/VCC versus VCE effect, or reversed directional effect, rejects this control-mask projection. Tick's masks are incomplete for some VMRG controls. |
| R05/R06; `branch_*` | Branch may pair with preceding VU; delay slot is single; taken branch adds a bubble; target PC mod8=4 starts singly. Compare taken/untaken, NOP/VU slot and target alignment independently. A robust absence or reversed sign of each frozen contrast rejects that branch component. |
| R07/R08; `*_use_g0..4`, `vector_raw_g0..4`, `register_reuse_*` | Vector results ready at issue+4, scalar loads at +3, scalar ALU at +1. A different plateau or residual gap after reconstructing issue-cycle distances rejects the readiness rule. Source-line gaps alone are not cycles: fillers can pair. |
| R09; `store_after_*_load_g0..4` | Unrelated load/store at issue distance2 incurs a bubble. Address dependence with the same issued stream or a different isolated distance pattern contradicts this structural-only explanation. |
| R10; dependent pair streams | Ares-profile pair selection waits as a group. If only first-half progress can explain repeatable whole-stream residuals versus the two frozen projections, reject group-wide readiness. CPU Count cannot timestamp individual issue groups directly. |
| R11/R12; `flags_*`, `acc_chain_*` | Compare→VMRG and accumulator chains have no additional flag/ACC interlock in the point model. A repeatable gap-dependent change with disjoint vector operands rejects that forwarding prior. Numerical mismatch rejects this experiment's functional contract and forbids timing interpretation. |
| R13/R15; `single_lane_*`, `fake_*` | VMOV destination is vector-ready4. Raw de4/12/20/28 alias semantic lane4 but cause raw-field false pairing conflicts. VNOP conflicts after MTC2/LTV, not ordinary LQV. Tick does not yet model that exact predicate: these test the pinned source table, not a fictitious complete Tick prediction. Unchanged functionality plus a reproducible contrary pairing pattern rejects the source predicate's silicon applicability. |
| R14; `reciprocal_*` | H reads previous high output and L consumes pending high input. Zero input yields lowffff/high7fff. Different exact outputs reject the narrow hidden-state oracle; timing does not test a general reciprocal latency model. |
| R16/R17; `dmem_*` | LQV at +8 transfers only8 bytes, preserving the rest. LDV transfers8 at either alignment. With opcode/issued stream fixed, default address penalty is zero. A reproducible address contrast in LDV controls rejects the zero-penalty prior. This does not establish a bank geometry; LQV byte counts differ at +8. |
| R18; `imem_*` | All code is IMEM-resident; loop effects arise from branches/readiness/fetch alignment, not an external instruction-cache miss. A residual only distinguishes this model from the tested traces, not a new IMEM cache. |

ANALYTIC: Frozen rejection screen for supported numeric projections: retain all
seven paired deltas, including negative values and Count wraps. Flag a timing
projection as contradicted when all seven residuals share one sign and the
absolute median residual exceeds `max(16 Count ticks, 10% of abs(projected
case-minus-null Count delta))`. For contrasts, use within-repetition differences
of paired deltas and the same screen on the frozen contrast. This is a planning
screen, not a confidence interval or automatic proof of physical pairing. Do
not tune thresholds, discard outliers, fit launch offsets or claim model
accuracy from passing. Raw-fake and divider cases require a later exact decoder
and/or distinct source-derived contrast analysis; missing Tick mechanisms must
not be presented as validated by the numeric projection.

HOST: The CPU records Count immediately around SP start-to-HALT polling;
uploads, DMEM initialization, hash checks and all logging are outside. Common
CPU launch/poll overhead is subtracted pairwise but may not cancel perfectly.
Each sample requires HALT+BROKE, completion marker, expected output hash and a
bounded timeout. CPU interrupts are disabled only for the measurement bracket.
No SP DMA or PI activity is initiated by the timed kernel. No guest instruction
may read/write RDRAM/RI/PI timing registers. Failure paths must obey the same
rule; shared recovery helpers that restore PI timing cannot be used here.

HOST: Provenance: [SCO-145 report](/SCO/issues/SCO-145#document-report),
[SCO-146 report](/SCO/issues/SCO-146#document-report), and local corpus
`n64-reference/acquisition/SCO145_TICK_SOURCE_PRESERVATION_2026-10-29.md`.
SGI Guide cover v1.1 / footers rev1.0, pp39–44,47–55,69–79,96–97; PDF SHA-256
`6ec646ba9bd836af9aa30ae90099af55dbaf291fbd8b39ff8be5664ada3bd668`.
Ares `47bab688e68c2939fa15de8200d7e2d109e3dd2a`, `rsp.hpp:154–262`,
`decoder.cpp:251–376`, `interpreter-vpu.cpp` (LQV225, LTV256, MFC2293,
SQV416, VADD524, VMOV1050, VRCP1334, VSAR1418). These are source and
documentation evidence, not reproduced physical measurements. Restricted
sources stay in the corpus; only locators/hashes and our new code are here.

HOST: Residuals (UNCLEAN): no independent review; no ROM execution; narrow,
sequential oracle and FNV32 collision risk; unmodelled raw fake/lane/divider
timing; whole-register/whole-ACC approximation; CPU observer noise and nominal
clock ratio; no calibrated DMEM bank map or DMA/RDRAM/PI contention; no
physical timing, quality, speed, fit or clean-data claim. The Q6 kernel and its
captures are not opened or modified by this experiment. Future execution and
strict runner belong to the Tensor64 Lead and another task.
