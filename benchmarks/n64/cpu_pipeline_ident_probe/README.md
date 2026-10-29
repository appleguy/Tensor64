# CPU pipeline parameter identification probe

**HOST build / ANALYTIC preregistration / UNCLEAN.** This is an unexecuted
libdragon ROM. There is no independent review, emulator completion or physical
measurement. No timing/model-quality/speed/fit claim follows from the build.
The Tensor64 Lead owns console execution; this directory contains no runner.

HOST: `gen_probe.py` defines 132 cases, two lengths per mechanism and cached
(KSEG0) / uncached (KSEG1) code aliases. Every case has an adjacent null control,
seven repetitions and deterministic Fisher–Yates ordering, xorshift32 seed
`0x19043064`. Pair direction is randomized separately. There are 1,848 rows.
All measured bodies are assembler-unrolled leaf functions with no compiler
scheduling; only the explicit branch cases contain conditional branches.

| ANALYTIC mechanism / case family | Controlled change / interpretation |
|---|---|
| `load_use_d0/1/2` | Cached load followed by dependent ADD with 0/1/2 intervening NOPs; equal four-word units, register-source null. |
| `alu_chain/independent` | Four ADDs/unit to one register or four independent registers; NOP control and exact output oracle. |
| `mult/dmult/div/ddiv` × `lo/hi` × `early/late` | Signed operands 7 and 3. Early MFLO/MFHI immediately follows operation; late inserts duration−1 independent ADDs. Lengths 1/8, other families 16/64. Null replaces multiply/divide and HI/LO read with NOPs. This separates a global stall from a HI/LO-only scoreboard if hardware differs from the model. |
| `branch_taken/not_taken_filled/empty` | Ordinary BNE with ADD or NOP in its executed delay slot. Taken skips a poison word; null has the same executed instruction count without a branch. Not-taken includes the same fallthrough NOP in both arms. No branch-likely claim. |
| `icache_hit/cold` | Same NOP body, warm null. Cold target invalidates its exact I lines through KSEG0 before Count. KSEG1 duplicate is a negative control for I-cache state. |
| `dcache_hit/miss` | Same-address repeated loads with one dependent use at distance 1. Miss invalidates two clean data lines before Count; only the first load should refill. Null has NOPs. Hit/miss difference, not the large-loop slope, identifies one refill. |
| `storeload_same/other_cached/uncached` | Store at offset0, load offset0 or16; cached and uncached DATA, crossed with both code aliases. Output and all 16 data words checked. Tests forwarding/drain behavior; the current model has no write-buffer implementation. |

HOST source: `measure.S` saves the caller outside timing, warms the exact body
through KSEG0, resets data/guards, prepares I/D state, executes SYNC, reads CP0
Count, calls the selected code alias, and reads Count after the return delay
slot. No C executes between cache preparation and measurement. Payloads begin
1,024 bytes into separate 4KiB blocks; final-ELF audit checks that the hot Count
line does not conflict with any payload line. Cold I-cache work is strictly
after the warm call and outside Count. CACHE operations never use KSEG1.

HOST source: each repetition retains raw start, end, modular delta, output,
case/role, exact code/data addresses and status in RDRAM. USB output occurs
after all timing. No RSP, RDP, audio, SD or transfer engine is started by the
probe. VI scanout is disabled; its timing registers are unchanged. Interrupts
are disabled across each pair, restored between pairs. Count and PRId (CPU
processor identifier) are the only CP0 reads. No CP0, RI, RDRAM or PI timing
register is written or side-effecting RDRAM configuration register read.
Static PI timing fields are read before and after; they must agree.

ANALYTIC: `freeze_predictions.py` uses the unchanged `codesign/pipeline/cpu.py`
with exact linked PCs and warm/cold state, and freezes target-minus-null Count
projections. The raw bracket overhead is uncalibrated, so no absolute interval
or calibrated pass band is asserted. Branch recovery, store-buffer behavior,
uncached instruction fetch and CP0 read interlocks remain explicit gaps.
Uncached-code points remain symbolic (`Delta_body + Delta_instruction_fetch`),
with a cached-trace reference only. Numeric bounds for an unsupported mechanism
would be invented. Memory-service priors are sensitivity assumptions.

HOST primary lineage: NEC VR4300-family User's Manual U10504EJ7V0UMJ1, 7th ed,
2000, §4.1 pipeline; §4.6 interlocks (load-use §4.6.5 p110); Table3-12 p76
MULT/DMULT/DIV/DDIV; §6.3.3 Count p164; §11 cache geometry; §16 CACHE.
PDF SHA256 `b7c1900f1707a4b238ebd82af1669e9628e4df4875ceabfa012a9d95b4716b75`.
[Pinned primary artifact](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/docs/vr43xx.pdf).
Private manual bytes remain in the research corpus. The late family manual is
not proof of each retail CPU stepping. The current model and its research
lineage are recorded in the preregistration, including unresolved global
multiply/divide stall conventions. Coverage is deliberately non-exhaustive.

HOST build sequence (existing environment; no installations):

```sh
PY=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026/bin/python
$PY -m pytest -q benchmarks/n64/cpu_pipeline_ident_probe/test_probe.py
# Commit source before the final build; use a new private build directory.
make -C benchmarks/n64/cpu_pipeline_ident_probe \
  N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain \
  BUILD_DIR=<private-build-directory> PROBE_BUILD_ID=<source-commit> all
$PY benchmarks/n64/cpu_pipeline_ident_probe/freeze_predictions.py \
  --elf <private-build-directory>/cpu_pipeline_ident_probe.elf \
  --rom benchmarks/n64/cpu_pipeline_ident_probe/cpu_pipeline_ident_probe.z64 \
  --toolchain /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain \
  --output benchmarks/n64/cpu_pipeline_ident_probe/preregistration_v1.json
# Commit preregistration BEFORE any console run. Then write_build_receipt.py
# binds source/freeze commits, exact ROM, case list, toolchain and build log.
```

HOST strict verifier: `verify_capture.py --capture <private-raw> --case-list
<generated-case-list> --build-receipt <receipt> --rom <exact-ROM> --output <new-json>`.
This remains **UNBOUND** without `--runner-receipt`. It checks the committed
preregistration before opening raw results; no output overwrite. It rejects
bad schema/build/hash/seed/order/duplicates/oracle/status/address/wrap/CRC,
missing completion, changed PI values and invalid apparatus bindings. The
fixed framing is UTF-8 LF records, `T64CPU,START`, 1,848 `T64CPU,SAMPLE`, then
`T64CPU,DONE,samples=1848,errors=0,crc32=<CRC of START and SAMPLE bytes>`.
There is no SRAM save or generic SAVE_DMA_COMPLETE marker in this ROM.

HOST Lead handoff — required runner receipt (the runner belongs to another task):

- `schema=t64_cpu_pipeline_ident_run_v1`, `status=complete`, UTC `started_utc`
  and `finished_utc`, UUIDv4 `runner_session_id`. Before the passive listener,
  the runner creates the fresh session and prefixes raw output with exactly
  `T64RUNNER,SESSION,id=<uuid>\n`; retain its marker creation/listener times.
- `capture_sha256`, `capture_size_bytes`, `rom_sha256`, `rom_size`,
  `readback_sha256`, `byte_for_byte_match=true`, `passive_listener=true`.
  Preserve actual ROM readback and unedited capture privately.
- `shared_lock_path=/tmp/tensor64-sc64-supervisor.lock`, pinned
  `helpers_sha256`, `console_identity`, `cart_identity`, `boot_state`.
  Record region/board/CPU markings, cart firmware/gateware, ambient/thermal,
  host USB state and external clock calibration, with unknowns stated.
- `build_receipt_sha256` is SHA256 of canonical sorted compact JSON (not the
  pretty-printed receipt bytes); `prereg_sha256` hashes exact frozen JSON
  bytes and `prereg_commit` is its commit. Run must start after that commit.
  The receipt records the canonical hashing helper and source pins.
- Bound session and stop conditions, capture completion/failure and teardown
  outcome belong in the runner's receipt. No AUX polling during timed work.
  `T64CPU,DONE` is the guest completion condition. No runner is supplied here.

ANALYTIC residuals: no independent review or original-console completion;
no calibrated Count frequency; no universal timing constants; no clean-data,
training, model-quality, speed or hardware-fit conclusion. Null cancellation
does not remove all path/layout/branch effects. One future console run cannot
establish population-wide behavior. Lead execution remains a separate task.
