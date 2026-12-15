# Tensor64 N64 timing baseline

This ROM is a measurement instrument, not an inference runtime. It emits CSV-like `T64BENCH,` records through libdragon's emulator log (`stderr`). Timings are guest CP0 Count differences at 46.875 MHz.

## One-pass real-hardware telemetry ROM

Build the optional SRAM-backed machine characterization variant with a unique
build directory (Make does not track changes to compiler flags):

```sh
cd benchmarks/n64
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make -j4 BUILD_DIR="$HOME/n64build_hardware_telemetry" MODEL_HARDWARE_TELEMETRY=1
```

This creates `hardware_telemetry.z64`; the build target patches its game ID to
`NZL` to select the 32 KiB SRAM save area. The ROM runs the existing CPU/RSP/PI
baseline probes plus deterministic integer and floating-point CPU loops,
uncached RDRAM read/write/copy and stride sweeps across 4 KiB–1 MiB, cache
working-set comparisons, PI source/destination byte-alignment sweeps at 4–16
KiB, and an asynchronous 1 MiB PI transfer overlapped with CPU work. FP
throughput kernels use four independent accumulators to reduce dependency-chain
effects. The added sweep cases store five raw CP0 Count samples and a checksum
where applicable; the existing full-asset PI read is a single sample. RDRAM
size and Expansion Pak detection are recorded at startup. Run the ROM once on the console; it
stops after writing the final save record. `T64HW02` data is a 32-byte
big-endian header followed by newline-delimited records. The header contains
payload length, CRC-32, state marker (`DONE` means the run finished; `RUN!` is a
finished phase checkpoint; `PART` marks a checkpoint payload before its final
state-word update), flush sequence, and tick rate. The ROM writes
checkpoints after the CPU/RSP/PI baseline probes and each added benchmark phase.
Save data uses the ROM's 32 KiB SRAM allocation. Keep the full
32 KiB SRAM image when exporting it from SummerCart64; uploading the raw image
preserves the header and checksum. Do not interpret Ares timings as physical
console timings.

For an Ares persistence smoke run, use the explicit save-completion wait
option. It waits for the ROM's final SRAM DMA, then leaves Ares open until the
cartridge is unloaded or its ROM window is closed. Ares writes the `.ram` file
when the cartridge unloads; the launcher waits for that file before returning.

```sh
tools/run_ares_mac.sh "$PWD/hardware_telemetry.z64" telemetry_ares_smoke 900 --wait-sram-done
python3 extract_hardware_telemetry.py /tmp/ares_runs/telemetry_ares_smoke/telemetry_ares_smoke.ram -o telemetry_ares_smoke.csv
```

After the launcher reports `T64BENCH,SAVE_DMA_COMPLETE,DONE`, use Ares's
Nintendo 64 → Unload menu or close the ROM window. The launcher then returns
after `<run_name>.ram` appears. Keep the Ares log and ROM hash with the CSV;
this is an emulator persistence check, not hardware timing evidence.

After copying the raw 32 KiB SRAM image to `telemetry.sram`, validate it and
extract the record for upload:

```sh
python3 extract_hardware_telemetry.py telemetry.sram -o telemetry.csv
```

For a CRC-valid `RUN!` phase checkpoint or `PART` payload, add `--allow-partial`.
Partial extraction does not establish that the payload is the last intact
checkpoint if power was lost during a later SRAM update.

### LLM co-design measurements and status indicator A/B

The Falcon ROM records the workload that matters for the current co-design:
fixed-prompt decode steps, bytes read from the actual weight pack, RSP GEMV,
dequantization epilogue, attention/Mamba, and the controlled PI replay of real
Falcon slabs. The CPU/RSP/RDRAM probes remain available as context for a
specific optimization hypothesis. Generic particle and RDP fill/texture
benchmarks are excluded from this workstream.

During live decode the screen shows a 12-cell logit-margin meter (top-1 minus
top-2 logit gap). It updates after the first output token and every fourth token
thereafter. `FALCON_STATUS_INDICATOR=1` enables the meter; `=0` keeps the same
console refresh cadence and numeric margin but omits the cells. The telemetry
payload records each `UI_STATUS` refresh duration and an `UI_STATUS_SUMMARY` with
total, mean, and per-output-token render ticks. Compare the two builds to
estimate the added cost of the small, infrequent indicator in the actual model
screen. The rendering ticks are reported separately from model-step ticks.
Each capture also stores a hash of the generated token IDs; the comparison tool
rejects pairs whose outputs differ or whose prompt, build length, hardware
settings, or model-pack size do not match.

#### How this fits the model co-design program

This fixed Falcon pack is a hardware baseline, not a ranking of custom model
candidates. The [native architecture study](../../docs/N64_NATIVE_ARCHITECTURE_STUDY_2026-10-03.md)
and [living co-design notes](../../docs/N64_ARCHITECTURE_CODESIGN_NOTES_2026-10-02.md)
remain the experiment authority, including model families F1/F2/F3, the E1-E14
matrix, Section 9's N64-specific hypotheses, and Table 8a's machine balance.
For a changed model, preserve its pack, source, configuration, and evaluation
data hashes; Falcon token agreement is a diagnostic, not the quality gate.

Use the stages in those notes when extending this ROM work:

1. Evaluate candidate models in a native integer-contract harness first. Keep
   per-domain loss and task success, rare-name/number copying, 64/128/256-token
   continuation behavior, recurrent-state stability, packed bytes per token,
   and peak RDRAM use. Compare F1/F2/F3 and format/router ablations at matched
   training and token budgets where available.
2. Port only candidates that survive the quality and memory gates to targeted
   N64 kernel runs. E12 measures actual sequential/random PI service and
   contention; E13 measures the candidate's real RSP unpack, GEMV, epilogue,
   recurrence, and attention path. Record issue bytes and concurrent VI/CPU/RSP
   conditions; Ares remains a separate guest-model result.
3. Use E14 for repeated physical-console runs across prompts and context
   positions, reporting p50/p95, output quality, time to first token, seconds
   per token and per text unit, and task success. The current two ROM builds
   isolate the status meter's refresh cost on the Falcon screen; they do not
   stand in for this candidate-level evaluation.

Prior negative gates still matter: aggressive vocabulary pruning, untrained
FFN gates, B2 post-hoc row-affine/outlier scale collapse, and speculation under
the current memory/timing profile should not become targets again without new
native quality and resource evidence. Keep B1 RSP microcode evaluation distinct
from its known-slower VR4300 software emulation, and retain the historical
bit-exact Falcon path as an optional reference for Falcon-local comparisons,
not as a repository-wide acceptance gate for new architectures.

#### Architecture building-block probes

Full Falcon timings alone cannot tell us whether a different architecture's
operators are efficient. Before full student decoders exist, add shape-faithful
fixture packs and isolated N64 probes. Report guest ticks per operator/token,
bytes read/written, scratch and peak RDRAM, checksums, and numerical error
against a host integer-contract oracle. These are kernel cost measurements;
they do not establish language quality.

| Building block | Existing evidence | Probe variants and decision metrics |
|---|---|---|
| Recurrent stage | Falcon logs Mamba prep/scan/gate inside decode; the RSP INT16 scan is implemented. | F1/F2 state sizes and 64–1,024 updates; compare recurrence/state formats. Measure ticks per update, state traffic, peak memory, saturation and state/output drift. |
| MoE routing and expert access | Host co-design analyses cover contribution-aware FFN routes; no target-side expert router/fetch probe is wired into this ROM. | Top-one/shared versus top-two, 4/8 experts, hot/cold and pinned/streamed experts. Measure router cycles, useful/wasted PI bytes, descriptor gaps, load balance and resident bytes. |
| MTP / draft verification | Host speculation analysis rejects B=2/3 for the current Falcon memory/timing profile. | Separately time predictor-head cost and block verification; compare full state copy, per-layer delta, and replay. Report accepted tokens per tick, extra PI bytes, commit/rollback cost and peak state memory. Revisit only when a smaller candidate changes the budget. |
| Packed weight execution | Real group-64 INT4 GEMV and B1 epilogue paths are measured in Falcon; earlier target probes cover INT4/INT8 miniature FFNs. | Same tensor shapes and activations across affine INT4, row/tile-scaled INT4, INT2 and fixed-slot ternary. Separate storage bytes, metadata reads, unpack cycles/weight, RSP cycles, and output error. |
| PI/RDRAM contention | Current ROM replays actual Falcon slabs and reports PI/RSP timing; E12 in the architecture study specifies sequential/random transfers under concurrent load. | Add routed/expert access traces and candidate-format bytes; compare idle with VI, CPU and RSP load, and report completed/useful/discarded bytes. |

The first isolated operator capture is a separate T64HW02 schema-4 ROM. Build it
with the Expansion Pak Falcon pack omitted; these fixtures are synthetic and
do not load a language model:

```sh
make -j4 BUILD_DIR=$HOME/n64build_codesign MODEL_HARDWARE_TELEMETRY=1 \
  MODEL_CODESIGN_PROBES=1
```

It measures the existing N=64 INT16 Q15 RSP recurrence and an INT8 Q7 VR4300
state/update path at 768 rows for 1, 64, 256, and 1,024 updates. Each path is
checked against an independent 64-bit integer-contract oracle; the report also
includes state traffic, saturation counts, checksums, and INT8 drift relative
to INT16. The INT8 result is a CPU path, not a new RSP kernel. Packed probes
cover affine signed INT2, five-trits-per-byte ternary, and row-scaled signed
INT4 at 32x64 and 128x128. They separate format conversion, row-scale
application, and the shared INT4 RSP GEMV, then report exact dot mismatches and
output error against the source integer fixture. The converter reads uncached
RDRAM; these timings are not a cache-hot comparison. Extract captures with
`extract_hardware_telemetry.py`; schema 4 validates all 14 expected cases and
the passing oracle statuses. This first capture does not yet measure MoE or MTP.

The schema-5 co-design ROM extends those fixtures with two model-shaped probes. The
MoE probe matches F3's 16-block, width-384, four-way INT16 router and 151,040-byte
contiguous expert records. It measures top-one, streamed shared+top-one, resident
shared+top-one, and top-two policies, separating router ticks from PI transfer
ticks and reporting issued bytes, route distribution, and data/route hashes.

The benchmark research process is now staged explicitly in
../../docs/PHYSICAL_N64_BENCHMARK_LADDER.md, from measurement integrity and
hardware-envelope characterization through architecture motifs, composed layers,
trace-faithful simulation, full decoders, and production-margin validation.

Schema 15 makes the interactive Stage-4 sweep explicitly bounded. The fast
recurrent cases are 1, 16, and 64 updates; a 128-update characterization point
is deferred to case 37. The former 1,024-update long-horizon case is reserved
for the opt-in burn-in tail. Standard MoE cases use one deterministic fixture
block plus a sparse 64-byte-position integrity signature instead of hashing
each full expert record; the former first MoE/top-1 case is deferred to case 38.
The full 16-block route-distribution sweep and full-record hashing are burn-in
only. Build with MODEL_CODESIGN_BURNIN=1 to append the 1,024-update recurrent
stability run and full 16-block MoE traversal after all normal cases. Burn-in
records are labeled BURNIN_*, are not part of the 38-case progress count, and
update the on-screen elapsed/progress indicator at least once per minute of
measured work.

Schema 8 extends the co-design ROM with Stage-4 architecture-motif probes. It
adds a Falcon-like 512->1408->512 two-matrix SiLU versus three-matrix SwiGLU
streaming comparison, repeated streamed versus one-time-resident looped-depth
weight reuse, and 8K/16K/32K sequential vocabulary heads versus random and
clustered shortlist row access. These are physical structural-cost probes; they
do not estimate model quality and intentionally stop short of a full composed
layer, which belongs to Stage 5.
The synthetic expert bank is 1,208,320 bytes and exists only to reproduce the
record geometry and cartridge access pattern; it is not trained model data.

The attention probe measures int8-KV GQA execution at contexts 32, 128, 256, and
512 for F1-like 8Q/2KV and F3-like 6Q/1KV shapes with head dimension 64. It
reports dot-product, softmax, and value-reduction ticks separately, plus resident
KV bytes and logical KV reread bytes. This is a target-side operator-cost probe,
not a language-quality result and not a claim that the synthetic arithmetic is
bit-identical to a future trained student's attention implementation.

Physical telemetry builds can apply an explicit PI DOM1 profile immediately
before the benchmark workload with `BENCH_PI_LAT`, `BENCH_PI_PWD`,
`BENCH_PI_PGS`, and `BENCH_PI_RLS`. The defaults are `-1`, which leaves the
boot/header-programmed field unchanged. When any field is requested, the ROM
waits for PI idle, applies the requested values, reads the registers back, and
records a `T64BENCH,PI_PROFILE` row before entering timed work. A readback
mismatch makes the capture incomplete instead of silently labeling a run with
the requested profile. For example, the currently qualified conservative
high-throughput candidate is built as:

```sh
gmake -j4 BUILD_DIR="$HOME/n64build_codesign_pi57151"   MODEL_HARDWARE_TELEMETRY=1 MODEL_CODESIGN_PROBES=1 SC64_DEV_RELAUNCH=1   BENCH_PI_LAT=5 BENCH_PI_PWD=7 BENCH_PI_PGS=15 BENCH_PI_RLS=1
```

These flags are an experiment-control mechanism, not a portability claim: a PI
tuple remains physical-console/cart evidence and must retain the checksum and
stress qualification appropriate to that hardware.

Run the portable oracle and quality/resource gates first, then the isolated N64
probes, then a composed layer, and only then an end-to-end candidate. This keeps
an attractive kernel score from hiding router overhead, recurrent drift, state
allocation, or wasted cartridge traffic.

Build both variants with identical model, prompt, decoder flags, and distinct
build directories. The standard setup script builds the indicator-enabled ROM.

```sh
cd benchmarks/n64
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
COMMON_FLAGS=(MODEL_HARDWARE_TELEMETRY=1 MODEL_FALCON_DECODER=1 \
  MODEL_WEIGHTS_FILE=../../data/falcon-h1-tiny-90m-g64.t64f \
  FALCON_PIN_SLABS=4 SMOL_MAX_NEW=24 SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=1 \
  FALCON_EXTRA=-DT64_FALCON_FINE_PROFILE=1)
gmake -j4 BUILD_DIR="$HOME/n64build_status_off" "${COMMON_FLAGS[@]}" \
  FALCON_STATUS_INDICATOR=0
cp hardware_telemetry.z64 status_indicator_off.z64
gmake -j4 BUILD_DIR="$HOME/n64build_status_on" "${COMMON_FLAGS[@]}" \
  FALCON_STATUS_INDICATOR=1
cp hardware_telemetry.z64 status_indicator_on.z64
```

Export each run's save to a 32 KiB image and extract the newline-delimited
telemetry with `extract_hardware_telemetry.py`. Then compare one pair, or pass
repeated `--off` and `--on` arguments for multiple paired runs:

```sh
python3 compare_status_indicator.py --off status_off.csv --on status_on.csv
```

The 24-token build is intended for repeatable paired runs; the 2-token Ares
smoke configuration is only a build/persistence preflight. Compare Ares guest
ticks only with Ares guest ticks, and use paired physical N64 + SummerCart64
runs for hardware conclusions. The N64 console renders the indicator through
the existing console path; this measures its actual infrequent screen refresh,
not a standalone RDP fill-rate score. The published [n64-systembench RSP
test](https://github.com/rasky/n64-systembench) and [ModRetro M64 report](https://modretro.com/blogs/blog/m64-performance-and-accuracy-update)
remain useful prior art for targeted RSP and CPU workloads, but they do not
replace model-shaped kernel and full-decode measurements.

Build and run from the single canonical checkout at /Volumes/NVM/AI Coding Projects/Tensor64 on main; see docs/REPOSITORY_WORKFLOW.md. The standard benchmark configuration is unaffected.
Software-visible timing, capacity, cache effects, CPU/RSP performance, and PI
transfer/overlap are measured. The N64 does not expose software counters for
bus waveforms, RDRAM arbitration or bank occupancy, cache hits, voltage, or
temperature; those require external instrumentation and manually supplied
cartridge/console metadata. The ROM cannot identify SummerCart64 firmware or
user-configured PI timings; record those alongside the extracted CSV. Ares can
validate emulator-side save-image extraction; only a real SummerCart64 run can
establish physical console timings.

### Falcon decode-path PI capture

To measure the actual Falcon cartridge decode path as well as controlled PI
transfers, build the combined variant with the real pack. Use an 8 MiB N64 with
Expansion Pak and the SummerCart64 image installed. Generic builds leave the PI
timing registers unchanged when all `SMOL_PI_*` values remain -1. The current
physical diagnostic candidate explicitly uses the historically documented
fast Partner-N64 monitor profile LAT=2, PWD=9, PGS=7, RLS=3 and records the
values actually latched by the console:

```sh
cd benchmarks/n64
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make -j4 BUILD_DIR="$HOME/n64build_falcon_sc64_fastpi_diag"   MODEL_HARDWARE_TELEMETRY=1 MODEL_FALCON_DECODER=1   FALCON_STATUS_INDICATOR=1 FALCON_STALL_DIAGNOSTICS=1   FALCON_DEV_RELAUNCH=1 FALCON_PIN_SLABS=0   MODEL_WEIGHTS_FILE=../../data/falcon-h1-tiny-90m-g64.t64f   SMOL_MAX_NEW=2 SMOL_PROMPT=1 SMOL_PROMPT_TRUNC=1   SMOL_PI_LAT=2 SMOL_PI_PWD=9 SMOL_PI_PGS=7 SMOL_PI_RLS=3   FALCON_EXTRA=-DT64_FALCON_FINE_PROFILE=1
```

Run `hardware_telemetry.z64` once. It first uses a one-token prompt to prefill,
then emits two output tokens: one from prefill and one after an incremental
`SMOL_STEP` (n=1). The diagnostic build writes durable progress checkpoints
during that first incremental step, so its raw `SMOL_STEP` timing is explicitly
not benchmark-quality; use it to localize stalls, then repeat with
`FALCON_STALL_DIAGNOSTICS=0` for measurement. `FALCON_PIN_SLABS=0` is used on
the current physical build because the earlier pinned configuration collided
with the working heap on the 8 MiB console map.

The full-vocabulary head must publish the next complete forward+head PI
descriptor cycle after consuming the current head. Ares reproduced the earlier
stall at the first vocabulary slab of the first incremental head; after adding
that republish, the same diagnostic run progressed through all 32 vocabulary
slabs and reached `SMOL_RUN_DONE,1`.

After decode, the ROM pauses the ring pump and reuses that reserved ring memory
for controlled sweeps; it does not allocate a second large DMA buffer. It
benchmarks the real pack with
4 KiB, 16 KiB, 64 KiB, 256 KiB, and the Falcon maximum 488,448-byte slab size.
For each size it reads sequentially and at seeded uniform-random pack offsets,
with VI scanout active and with RSP INT4 GEMV traffic overlapping PI DMA. Each
sample uses the paused ring's first 488,448-byte slab as its only DMA buffer;
three samples are recorded per case. A second replay uses the actual unpinned
weight slab addresses in Falcon's layer-then-head
order, then a seeded permutation of the same requests, both with and without
RSP traffic. The random permutation keeps real tensor boundaries and slab
sizes; it tests reordered decode weight reads rather than random USB loading.

`SMOL_STEP`, `PI_ROOFLINE`, and fine PI records from the real decode are copied
into the same `T64HW02` SRAM payload before it is finalized. `PI_BLOCK` and
`PI_DECODE_SLABS` rows include issue-to-observed-completion tick distributions,
total bytes, wall time, the RSP submit-through-drain interval, checksums, and
rates in milli-MB/s (decimal). PI service-rate fields are marked invalid and set
to zero for RSP-overlap rows because command-submission time can contaminate the
observed PI completion interval. Wall rates still describe total bytes over the
full case interval. The RSP interval includes time waiting for the PI transfer
and is not standalone RSP service time. The PI timing registers and requested
build-time override profile are recorded; generic builds do not change them,
while the fast-PI diagnostic above does. The SummerCart64 firmware version
still needs to be recorded manually. The VI framebuffer is held static during
the controlled sweeps and remains scanned out; the actual decoder run also uses
its ordinary on-screen rendering.

### SummerCart64 reset and relaunch semantics

Treat cart state reset, N64 console reset, and ROM relaunch as different
operations. `sc64deployer upload ROM` stages a ROM without resetting the N64.
Pressing the physical N64 Reset button performs the console reset and boots the
currently staged ROM through the configured SC64 boot path. By contrast,
`sc64deployer reset` resets SummerCart64 state to its power-up state and is not
a substitute for the N64 Reset button.

Hardware-development builds with `SC64_DEV_RELAUNCH=1` initialize the
SummerCart64 AUX channel and register a libdragon CART interrupt handler.
Ping/Halt/Reboot messages are acknowledged from the interrupt path, with Reboot
entering the IPL3 warm-relaunch path directly. The interrupt handler deliberately
does no telemetry formatting, allocation, filesystem work, or console rendering,
so host control can remain reachable even when ordinary code is blocked waiting
for PI. The older safe-point polling remains as a fallback. This supports
`sc64deployer upload --reboot` once a supporting ROM is already running.

Physical-hardware ROMs also install a minimal CPU exception handler and a startup
recovery gate. Exceptions persist a version-2 crash capsule containing the
complete libdragon register frame, PI register state, and telemetry sequences;
the exception handler then enters a tiny AUX recovery loop and does not render a
console or generate an on-target backtrace. A separate live checkpoint remains
intact alongside the crash capsule. On the next boot, an incomplete run, crash
capsule, or legacy probe journal triggers a 10-second evidence-recovery window.
Tensor64 keeps AUX active during that window, writes a recovery acknowledgement,
and on real SC64 hardware warm-relaunches automatically so one physical Reset
can both expose the old SRAM and start the newly staged ROM. The acknowledgement
fingerprints the recovered evidence so the warm relaunch does not loop forever.

PI calibration additionally arms a one-shot R4300 timer watchdog around each
issued raw PI DMA. A healthy transfer disarms the timer before it fires. If a
DMA remains stuck for 1.5 seconds, the timer interrupt snapshots PI state into
RDRAM, asserts PI reset/interrupt-clear, restores the boot-safe DOM1 timing, and
returns. Normal context then persists a `PI_WATCHDOG` record and live error
checkpoint. This is independent of the in-loop PI timeout; a pathological state
that prevents the timer interrupt from running can still be recovered through
the SC64 CART-interrupt Reboot path if that interrupt remains serviceable.

For host work, `scripts/sc64_live.py` serializes access to the cart, prefers the
SC64 libftdi transport, can start Ares before a physical upload (`upload --ares`),
streams the low-frequency `T64LIVE` USB event channel, and can automatically
download and symbolize SRAM when a recovery window is announced. It does not
poll SRAM during timed benchmark intervals. Example:

```sh
python3 scripts/sc64_live.py upload \
  dist/summercart64_payload/Tensor64-SC64-PI-Frontier-Lab-v1.12.z64 \
  --ares --label pi-frontier-v112
python3 scripts/sc64_live.py watch \
  --elf dist/summercart64_payload/host-tools/Tensor64-SC64-PI-Frontier-Lab-v1.12.elf
```

Recovery escalation is explicit rather than treating every reset as equivalent.
Outside timed measurements, sc64_live.py diagnose --allow-pi-abort probes the
SC64 host control plane and the guest AUX echo separately. Pass the strongest
recovery already attempted with --last-recovery. A live SC64 USB channel with
a dead guest AUX path recommends physical RESET; if the same condition persists
after --last-recovery physical-reset, the supervisor recommends a full
power-cycle instead of looping on RESET. If AUX remains dead after a power
cycle, the supervisor stops escalating resets and recommends hardware
diagnostics (SC64 SDRAM/built-in tests, power margin, cartridge contacts, and
console state). An unavailable SC64 USB channel is kept distinct because a
host USB/backend problem can mimic a dead cart.

This policy is deliberately conservative. SummerCart64 issue-history evidence
includes maintainer observations that reset/relaunch state can affect the next
ROM and a separate physical report where console RESET did not recover operation.
Those observations motivate the escalation ladder; they are not treated as proof
of a specific Tensor64 failure mechanism.

The first physical fast-PI diagnostic on SC64A9NQ69 / firmware v2.20.2 latched
LAT=2, PWD=9, PGS=7, RLS=3 and completed model load/initialization, but then
stalled with the SC64 reporting `PI FIFO flags: Read wait` immediately after
the production ring was enabled. The durable log ended at `SMOL_INIT`, before
`SMOL_PROMPT`. This is evidence that small/DFS reads surviving a timing profile
does not establish safety for the large direct-DMA ring path.

`FALCON_PI_QUALIFY=1` therefore qualifies timings before enabling the production
ring. It reads the first production tensor slab at the boot/header timing to
obtain a reference hash, then tests a bounded ladder (32/16, 16/14, 8/12,
4/10, and the requested LAT/PWD, with the requested PGS/RLS), each with a
half-second DMA timeout. Failed transfers are aborted via PI reset; only
CRC-equivalent/hash-equivalent transfers compete on elapsed ticks, and the
fastest passing profile is selected. If none beats the boot timing, the boot
timing remains active. These qualification transfers are startup diagnostics
and are not part of decoder timing.

The 23.8 MiB/s microSD/USB loading figure is not treated as a PI result. Compare
the measured physical cartridge-ROM PI rates against the 24.000 MB/s decimal
planning case. Ares can check ROM execution and save integrity, but only a
physical N64 + SummerCart64 run can establish whether that planning case is
usable. Export the raw 32 KiB SRAM image and use the extractor above. Alongside
the image, record the console board/revision, Expansion Pak make, SC64 firmware
and FPGA version, SD card/model, PWD/RLS values, power source, exact ROM and
pack hashes, and whether the run was cold or repeated. The firmware version is
not discoverable by the ROM and must be supplied with the capture.

## Native macOS build

The build uses the native macOS/arm64 libdragon SDK and MIPS toolchain; no x86 container is involved.

```sh
cd benchmarks/n64
N64_INST=/Users/tech/.local/share/n64-toolchain gmake
```

The Makefile generates a deterministic 1 MiB PI source asset, packages it in DragonFS, and builds `tensor64_bench.z64`. The SDK host tools `n64tool`, `n64sym`, `n64elfcompress`, and `mkdfs` must be in `$N64_INST/bin`.

## Interactive prompt prototype

Build the native macOS/arm64 ROM with the currently measured direct compact-INT8 RSP readout and CPU non-readout path. The interactive build defaults to the seed-42 model pack and exact tokenizer preserved on NVM, including after `gmake clean`:

```sh
cd benchmarks/n64
N64_INST=/Users/tech/.local/share/n64-toolchain gmake \
  MODEL_INTERACTIVE_UI=1 \
  MODEL_RSP=1 MODEL_RSP_STAGED_NON_READOUT=0 MODEL_RSP_DIRECT_READOUT=1
open -a /Applications/ares.app "$PWD/tensor64_prompt_demo.z64"
```

The preserved source pack and tokenizer are now local to the NVM checkout, so the defaults above also support `gmake clean` followed by a rebuild. The default source pack is the seed-42 short-convolution + periodic-GQA checkpoint trained for 49,999,872 tokens at `results/tensor64-model-hybrid-seed0042-int8-49999872-v2-2026-10-01.bin`; the exact tokenizer JSON is `../../data/miniature/data/wikitext103-byte-bpe-8192.json`. Override `MODEL_WEIGHTS_FILE` or `MODEL_TOKENIZER_FILE` only to select different inputs.

The menu uses D-pad up/down to choose the frozen 3-, 8-, or 16-word prompt. A begins a top-k categorical decode of up to 100 tokens (top-k 40, temperature 0.8, fixed sampler seed 10600); B stops at the next model-step boundary. After a run, A repeats that prompt and B returns to the menu. Set `MODEL_TOP_K=0` to build deterministic greedy decoding, or override the interactive defaults with `MODEL_TOP_K`, `MODEL_TEMPERATURE_MILLI`, and `MODEL_SAMPLER_SEED`. Decoder logs report forward and token-selection ticks separately. The default tokenizer input makes `generate_tokenizer_asset.py` create a compact ByteLevel piece table; the ROM checks its tokenizer SHA-256 against the loaded model pack before displaying text. The pack and tokenizer inputs are preserved outside `build/` so `make clean` is safe.

For an unattended smoke capture, add `MODEL_UI_AUTORUN=1` to the interactive build command. That ROM automatically decodes the 3-word prompt once at boot, renders progress and the generated text, then waits on the result screen. Omit the option for the controller-driven menu ROM.

The first native Ares smoke capture reached the incremental generating screen and completed 100 tokens; see the [interactive UI smoke report](results/ares-v148-native-macos-arm64-model-decoder-ui-smoke-hybrid-seed42-3word-8m-2026-10-01.md) and its raw log. The 50M checkpoint has also completed a sampled 100-token Ares capture; see the [quality-iteration report](results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-hybrid-seed42-50m-3word-8m-2026-10-01.md) and raw log. If Ares has no controller configured, set mappings under **Settings → Input → Nintendo 64 → Controller Port 1 → Gamepad** (for example, Up/Down arrows, A=Z, B=X), or connect a controller. The smoke run used autorun, so controller input still needs an interactive session to verify.

An additional autorun ROM uses the 100.48M-token TinyStories-adapted seed-44 checkpoint and completes the same sampled 100-token prompt in Ares. The ROM is preserved as [`tensor64-prompt-demo-tinystories-hybrid-seed0044-100m-8m-2026-10-01.z64`](results/tensor64-prompt-demo-tinystories-hybrid-seed0044-100m-8m-2026-10-01.z64); its [smoke report](results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-tinystories-seed0044-3word-8m-2026-10-01.md) and [raw log](results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-tinystories-seed0044-3word-8m-2026-10-01.log) record the checkpoint and pack hashes. The sample remains incoherent, and Ares timing is not a physical-console estimate.

The current libdragon text console displays ASCII directly and substitutes `?` for non-ASCII code points. The tokenizer asset preserves the original byte-level pieces; the display conversion is intentionally small for this first UI. Use `gmake clean` before changing build-time sampler or autorun flags because Make does not track changes in those CFLAGS.

This is an emulator prototype, not a performance-approximate N64 simulator. Guest timing and memory figures are diagnostic only; they do not establish physical-console performance. The tokenizer JSON is preserved in the ignored NVM data directory with SHA-256 `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`. The copied `data/miniature/` tree includes the source WikiText shards, tokenized arrays, tokenizer, and manifest; it is excluded from Git because it is a local research-data artifact.

## Workloads

- `CPU_I8_DOT`: native VR4300 C loop over signed INT8 weights and activations. Each sample performs 65,536 distinct MACs.
- `CPU_F32_MATVEC` / `RSP_Q16_MATVEC`: same 32-vector × 4×4 shape and 32,768 MACs, using FP32 CPU math and the libdragon sample's Q16.16 RSP transform. This remains a primitive proxy, not a matched quantized GEMV.
- `RSP_DMA_TO_DMEM` / `RSP_DMA_TO_RDRAM`: 32, 128, and 512-byte transfers through an RSPQ overlay. Each interval includes dispatch and synchronization.
- `GEMV_*`: matched signed-INT8-value GEMV on CPU and RSP for projection, QKV, FFN, and 8K-vocabulary-head shapes. The RSP widens values to INT16 lanes and processes all output tiles in one RSPQ command. It uses 2 KiB weight tiles, reuses the activation vector across output tiles, and transfers the full output back to RDRAM.
- `PI_DMA`: blocking cartridge-ROM→RDRAM reads from 4 KiB to 1 MiB, with data signatures.

The GEMV oracle is an independent int64 accumulation. For each of six shapes, five operand patterns include mixed signed values and both extreme cases. The maximum positive and negative sums are bounded by `K*16384` and `K*(-16256)`; `K≤512`, so both fit signed int32. The RSP uses signed 16-bit lanes and does not saturate.

## PI boundary measurements

Use the [fixed-pattern first-read test](l1_pi_aperture/README.md) for matched 16–40 byte requests at a page edge and in the interior. Use the [boundary fixture](l1_pi_boundary/README.md) for larger, differently aligned ranges. Both preserve the first response for comparison before any recovery.

## Captures

### First ROM baseline

The initial native Ares v148 run uses libdragon `e356bf3` and GCC 16.2.0. Its raw log and compact report are [`results/ares-v148-native-macos-arm64-2026-09-30.log`](results/ares-v148-native-macos-arm64-2026-09-30.log) and [`results/ares-v148-native-macos-arm64-2026-09-30.md`](results/ares-v148-native-macos-arm64-2026-09-30.md). The scalar CPU INT8 dot was about 0.985M MAC/s; ordinary ROM→RDRAM PI reads were about 5.26 MB/s decimal in the larger test sizes. These are Ares guest-time baselines.

### Matched INT8 GEMV

The latest complete capture is [`results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.log`](results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.log), with its derived five-sample median report at [`results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md`](results/ares-v148-native-macos-arm64-gemv-final-v2-2026-09-30.md). ROM SHA-256: `9977f140aeda4d51d2a005b47fed8270b885dfdb445f447e6f840b8a8e81b2f4`.

| Shape | MACs | CPU INT8 uncached median | RSP complete invocation median | CPU/RSP ratio |
|---|---:|---:|---:|---:|
| 64×64 projection | 4,096 | 31,098 ticks | 11,626 ticks | 2.67× |
| 384×128 QKV | 49,152 | 371,139 ticks | 95,905 ticks | 3.87× |
| 512×128 FFN expansion | 65,536 | 494,795 ticks | 127,166 ticks | 3.89× |
| 128×512 FFN contraction | 65,536 | 492,692 ticks | 106,772 ticks | 4.61× |
| 256×256 projection | 65,536 | 493,359 ticks | 113,228 ticks | 4.36× |
| 8,192×256 vocabulary head | 2,097,152 | 15,775,284 ticks | 3,542,633 ticks | 4.45× |

All 30 full-vector correctness records had zero mismatches across CPU INT8, scalar/unrolled INT16, cached-alias CPU variants, and RSP paths. The final log has the completion marker and no Ares cache-coherency or memory-expansion warnings. It reports 8 MiB RDRAM with an Expansion Pak. The ROM checks memory size and skips the large vocabulary head on 4 MiB systems.

`GEMV_RSP_I16_COMMAND_SYNC` includes RSPQ dispatch, activation and weight DMAs, tiled arithmetic, output DMA, and synchronization. `GEMV_RSP_I16_INVOCATION` also includes activation cache invalidation and widening to INT16. Full weight widening is setup work outside both intervals: this test does **not** measure the final packed weight format or INT4 decode. Cached-alias CPU timings are Ares-specific cache-path observations; they do not establish physical N64 cache behavior.

The earlier INT8 RSP overlay used a 3,680-byte (`0xe60`) DMEM data image. The final INT4 candidate uses 3,712 bytes, including 32 bytes of VOR/VLT/VMRG constants, and leaves 384 bytes in 4 KiB DMEM. It reuses the same 2 KiB weight tile, 1 KiB activation, and 64-byte output area; no second tile is present.

### Initial packed INT4 scalar-decoder capture (historical)

The initial packed signed INT4 prototype reused that same logical tile and scratch. It DMA-loaded 512 bytes per tile into the existing 2 KiB weight area, then extracted nibbles in scalar GPR code and wrote eight signed lanes with `mtc2`. Its five-sample medians and raw capture are in [`results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.md`](results/ares-v148-native-macos-arm64-gemv-i4-4m-2026-09-30.md) and the adjacent `.log`; ROM SHA-256: `5d38d74806fab9151d50f9f90fce54fa4259c1fc462799d12aeccb522829cea3`.

The Ares v148 run uses exactly 4 MiB RDRAM, reports no cache or memory warnings, and completes all 30 INT4 CPU/RSP shape-pattern checks with zero mismatches against an independent int64 oracle. The packed 8,192×256 output head occupies 1 MiB and completes as 32 commands of 256 rows. This demonstrates that the benchmark allocation fits Ares's 4 MiB map; it is not a full-model residency result or physical N64 timing.

| Shape | CPU packed INT4 median | RSP packed INT4 invocation | Same-run widened-INT8 RSP | INT4/INT8 RSP |
|---|---:|---:|---:|---:|
| 64×64 projection | 55,674 ticks | 25,321 ticks | 11,793 ticks | 2.15× |
| 384×128 QKV | 665,572 ticks | 264,956 ticks | 95,999 ticks | 2.76× |
| 512×128 FFN expansion | 886,927 ticks | 352,738 ticks | 127,233 ticks | 2.77× |
| 128×512 FFN contraction | 885,886 ticks | 330,832 ticks | 106,768 ticks | 3.10× |
| 256×256 projection | 886,357 ticks | 337,767 ticks | 113,202 ticks | 2.98× |

The packed RSP invocation is 2.15–3.10× slower than the same-run widened-INT8 path on common shapes, despite transferring one quarter as many weight bytes as that path's INT16 RSP tiles (and half as many as compact INT8 source weights). Scalar decode and lane placement are the leading bottleneck hypothesis; component timing should verify their contribution. CPU packed INT4 is about 1.8× slower than scalar CPU INT8. These are unscaled arithmetic fixtures, not quantized-model quality results.

At the time, GPT-6.1 Sol recommended a bounded vector-based decoder experiment and an equally segmented head comparison. Those experiments are complete; the final evidence is summarized next.

### Final packed INT4 vector-sign-extension candidate

The retained candidate still extracts raw nibbles through GPR operations and eight `mtc2` lane writes, then performs sign extension in vector registers with `VOR`, `VLT`, and `VMRG`. It reuses the packed 512-byte tile in the existing weight scratch. The final RSP data image is 3,712/4,096 bytes, leaving 384 bytes; this includes 32 bytes of vector constants in addition to shared RSPQ data, the overlay header, and the saved GEMV buffers.

The corrected [Ares v148 8 MiB capture](results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log) reports Expansion Pak present, 30 correctness records with zero mismatches against the independent int64 oracle, a completion marker, and no cache or memory warnings. Its [derived report](results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.md) preserves the ROM/log SHA-256 values and all medians. Both head paths run as 32 commands of 256 rows; the earlier nominal final capture is superseded because it compared a segmented INT4 head against a single-command INT8 head.

| Shape | Packed INT4 RSP invocation | Same-run widened-INT8 RSP | INT4/INT8 RSP |
|---|---:|---:|---:|
| 64×64 projection | 24,997 ticks | 12,005 ticks | 2.08× |
| 384×128 QKV | 260,887 ticks | 96,292 ticks | 2.71× |
| 512×128 FFN expansion | 347,316 ticks | 127,473 ticks | 2.72× |
| 128×512 FFN contraction | 324,834 ticks | 107,010 ticks | 3.04× |
| 256×256 projection | 331,996 ticks | 113,442 ticks | 2.93× |
| 8,192×256 vocabulary head | 10,591,890 ticks | 3,569,797 ticks | 2.97× |

Both head paths use 32 commands of 256 rows. All six comparisons therefore have same-run INT8 controls, and the head segmentation matches. The packed candidate is still 2.08–3.04× slower in Ares despite transferring half as many weight bytes as the INT8 source representation. A separate 4 MiB capture showed 1.4–1.8% lower candidate medians than the initial scalar decoder on shared shapes; this small cross-run difference is not a paired measurement. Decoder selection is closed for now: retain this correct path provisionally, keep INT8 as the performance control, and proceed to scales and complete-block costs rather than continue decoder tuning.

Recreate the packed INT4 report from the corrected shared log with:

```sh
python3 benchmarks/n64/summarize_gemv_i4.py \
  benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.log \
  --rom benchmarks/n64/results/tensor64-bench-gemv-matched-head-final-8m-2026-09-30.z64 \
  --output benchmarks/n64/results/ares-v148-native-macos-arm64-gemv-i4-i8-matched-head-final-8m-2026-09-30.md
```

### FP32 per-row scale reference

The native Ares capture adds symmetric per-row scales and an FP32 CPU epilogue to matching expansion/contraction GEMV fixtures. A follow-up separates the epilogue loop from output consumption and times cache-alias invalidations independently. See its [component-separated report](results/ares-v148-native-macos-arm64-gemv-scaled-row-components-8m-2026-09-30.md), [raw log](results/ares-v148-native-macos-arm64-scaled-row-components-2026-09-30.log), and [preserved ROM](results/tensor64-bench-scaled-row-components-8m-2026-09-30.z64).

| Shape | RSP INT4 complete path | RSP INT8 complete path | INT4/INT8 | INT4 epilogue loop | FNV consume | Timed invalidations |
|---|---:|---:|---:|---:|---:|---:|
| 512×128 expansion | 390,775 ticks | 168,579 ticks | 2.32× | 20,669 ticks | 12,784 ticks | 608 ticks |
| 128×512 contraction | 359,445 ticks | 141,730 ticks | 2.54× | 3,388 ticks | 2,688 ticks | 204 ticks |

All 10 samples have exact CPU INT4, RSP INT4, and RSP INT8 dot agreement with their int64 oracles. CPU and RSP INT4 scaled-output checksums agree; eight explicit signed and unsigned ties-to-even cases pass. The fixed synthetic activation inputs lie exactly on the 1/128 grid, and the row scales are powers of two, so the observed low FP32 error is especially favorable. Maximum absolute weight-quantization error in this fixture is 2.63/1.63 output units for INT4 and 0.147/0.115 for INT8 on expansion/contraction; these synthetic errors do not estimate model quality.

The INT4 epilogue loop accounts for 5.3%/0.94% of its expansion/contraction complete paths. An optimistic removal-only calculation gives 1.056×/1.010× maximum speedups before replacement costs; this is not a complete-block result. The loop includes dot, scale, and bias loads plus output stores. The separately timed invalidations target cached aliases of `malloc_uncached` dot buffers that the CPU reads through uncached aliases, so their necessity is not established. Keep CPU FP32 epilogues in the first complete-block reference, and reconsider a fixed-point/RSP replacement only if its net savings matter after measuring the block.

The benchmark quantizes INT4 weights with s_w=max_abs/7 and clamps to [-7,7]; all-zero rows use scale 1. The RSP kernel still has raw INT4 correctness fixtures that cover −8. The INT8 control expands its 8-bit source weights to 16-bit RSP input, and its larger resident footprint is reported separately.

### Full width-128 SwiGLU block reference

The first complete reference is a synthetic width-128 → hidden-width-512 → width-128 SwiGLU block. It includes input preparation, gate/up/down RSP submissions, ordered CPU FP32 row-scale epilogues, `sigmoid_f32=1/(1+expf(-gate))`, `silu_f32=gate*sigmoid_f32`, product with the up projection, per-sample max-abs INT8 requantization, and consumption of every final output. The exact operation contract and limitations are in the [8 MiB report](results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-8m-2026-09-30.md) and [4 MiB report](results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.md); both use the same [ROM](results/tensor64-bench-swiglu-width128-semantics-final-8m-2026-09-30.z64) and preserve separate [raw logs](results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-8m-2026-09-30.log) and [4 MiB raw log](results/ares-v148-native-macos-arm64-swiglu-width128-semantics-final-4m-2026-09-30.log).

| Ares configuration | INT4 complete block | Widened-INT8 RSP complete block | INT4/INT8 |
|---|---:|---:|---:|
| 8 MiB + Expansion Pak | 1,217,017 ticks | 558,846 ticks | 2.18× |
| 4 MiB base RDRAM | 1,217,038 ticks | 558,730 ticks | 2.18× |

Both captures complete without Ares warnings and have zero gate/up/down dot mismatches over 10 path/sample records; all eight explicit signed ties-to-even checks pass. In the 8 MiB capture, the three epilogue loops account for 4.31% of the INT4 path and 9.65% of widened INT8. Removing only those loops at zero cost would cap isolated-path speedup at 1.045×/1.107×. SiLU/product plus dynamic intermediate max/requantization adds 10.90%/23.92%; removing those stages and epilogues at zero cost gives a different 1.179×/1.505× ceiling, not an expected gain. This favors keeping the first baseline in CPU FP32 and focusing any optimization review on the full boundary and projection path.

The synthetic INT8 source weights are constructed so INT8 reconstruction is nearly exact, so the low INT8 quantization error is not evidence about trained FP32 weights. The five inputs are related grid-aligned fixtures plus a zero-input case; no intermediate tie, clipping, or zero vector occurred, and biases make the zero-input case produce a nonzero hidden vector. The 4 MiB run shows this benchmark allocation completes under Ares's base-RDRAM map, not that a deployed model or peak working set fits. The per-representation payloads and simultaneous-allocation `mallinfo` snapshot are distinguished in each report. These results still do not establish quality, compact-INT8 RSP performance, or physical N64 speed.

### Trained miniature FFN activation traces

The ROM stages INT4 and widened-INT8 SwiGLU weights from model-derived validation traces. The asset contains six checkpoints (three seeds for dense GQA and short-convolution/periodic GQA), six layers each, and 16 feed-forward inputs per layer. Both Ares configurations read the full 6,839,040-byte asset and finish all 1,152 trace records with zero dot mismatches and zero emulator warnings. The latest rebuilt run adds explicit quantization edge fixtures and supersedes the earlier post-fix captures: [4 MiB](results/ares-v148-native-macos-arm64-miniature-edge-fixtures-4m-2026-10-01.md) and [8 MiB](results/ares-v148-native-macos-arm64-miniature-edge-fixtures-8m-2026-10-01.md).

| Family | Format | 4 MiB median / p95 | 8 MiB median / p95 |
|---|---|---:|---:|
| Dense GQA | INT4 | 595,136 / 600,952 ticks | 595,133 / 600,989 ticks |
| Dense GQA | Widened INT8 | 264,707 / 270,515 ticks | 264,695 / 270,670 ticks |
| Short-convolution + periodic GQA | INT4 | 594,460 / 600,491 ticks | 594,478 / 600,259 ticks |
| Short-convolution + periodic GQA | Widened INT8 | 264,102 / 270,162 ticks | 264,146 / 270,183 ticks |

The rebuilt edge-fixture ROM and exact trace bytes are preserved as [`tensor64-bench-miniature-edge-fixtures-2026-10-01.z64`](results/tensor64-bench-miniature-edge-fixtures-2026-10-01.z64) and [`tensor64-miniature-traces-2026-10-01.bin`](results/tensor64-miniature-traces-2026-10-01.bin). Both reports record their hashes. The runs used Ares CLI override `Input/Defocus=Block` so a defocused desktop would not pause emulation, plus an explicit Expansion Pak setting; these per-run overrides left the saved Ares preference unchanged. The Ares [official CLI documentation](https://github.com/ares-emulator/ares#command-line-options) documents `--setting name=value`.

Reproduce either report by running its adjacent `Reproduce the report with` command from the repository root. To repeat the capture, launch the preserved ROM with the recorded Ares settings and redirect output to the corresponding raw log. To create a new trace asset, use `experiments/miniature/export_n64_traces.py` with the matching frozen full-budget checkpoint root and dataset manifest. The raw checkpoints remain local experiment artifacts and are identified by hashes in the trace payload.

### One-format hybrid model-pack residency

The frozen short-convolution + periodic-GQA seed-42 checkpoint is exported as an aligned, self-describing v2 pack by `experiments/miniature/export_n64_model.py`. The pack contains 2,000,384 symmetric INT8 codes, 61,440 FP32 per-row scales, and 6,656 FP32 norm bytes across 52 named tensors; the complete image is 2,073,808 B including headers and zero padding. The exact [pack](results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin) and [manifest](results/tensor64-model-hybrid-seed0042-int8-pack-v2-2026-10-01.bin.json) bind it to the checkpoint, dataset manifest, tokenizer, and exporter hashes.

`model_residency.c` reads the asset directly into its final 16-byte-aligned RDRAM allocation. It validates all expected names and shapes, file and record bounds, non-overlapping ranges, alignment, zero padding, finite FP32 values, positive finite scales, and INT8 code bounds. Tensor views point into the one resident pack buffer; no second weight-payload copy is made. The ROM also reserves FP32 hybrid KV state and convolution history, prompt IDs, projection and attention scratch, FFN activations, the 8K logits vector, INT8/INT16 buffers, and a 2 KiB INT16 RSP weight tile.

The identical [ROM](results/tensor64-bench-model-residency-v2-2026-10-01.z64) completed under Ares v148 on both memory maps. The [4 MiB report](results/ares-v148-native-macos-arm64-model-residency-4m-2026-10-01.md) records 3,011,984 B system-heap use and 761,496 B free after the full reservation; the [8 MiB report](results/ares-v148-native-macos-arm64-model-residency-8m-2026-10-01.md) records 3,011,984 B used and 4,955,800 B free. Requested live pack, descriptors, state, and auxiliary buffers total 2,257,008 B. The ROM's allocator growth was 2,257,144 B, including 136 B allocator overhead. Both captures validated all 52 tensors without Ares warnings.

The Ares load and validation guest-counter intervals were about 18.73M ticks (0.400 s) and 8.79M ticks (0.188 s), respectively. They measure the embedded-ROM read and validation loops inside Ares; they do not predict physical N64, SummerCart64 SD, cartridge-PI, or token-generation timing. The subsequent fixed-prompt decoder runs on both maps; its heap counters exclude linked code/data/BSS and stack, and physical hardware calibration remains open.

Reproduce with `summarize_model_residency.py` and the exact ROM, pack, launch settings, and commands in each report. The validated pack has now been connected to the initial prompt-to-token decoder; see the captures below and the [phase decision memo](../../docs/PHASE0_DECISION_MEMO.md).

### Initial hybrid prompt-to-token decoder

The native macOS/arm64 ROM now has three fixed, pretokenized prompt fixtures (3, 8, and 16 words), each generating 100 greedy tokens at 4 MiB RDRAM. All 300 N64 output IDs exactly match their same-pack host references; the maximum compared top-two logit error across these trajectories is 7.45e-6. Prompt prefill is reported separately from incremental decode below. The 3-word case also ran at 8 MiB and matched all 100 tokens. These Ares guest counters are not physical tokens-per-second estimates.

| Prompt | Tokens | Prefill `decoder_step` ticks (Ares seconds) | Median incremental `decoder_step` ticks/call | Free heap after (4 MiB) | Max top-two logit error | Report |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 3 words | 4 | 73,136,392 (1.56 s) | 18,763,038 | 747,216 B | 7.44e-6 | [4 MiB](results/ares-v148-native-macos-arm64-model-decoder-4m-2026-10-01.md) |
| 8 words | 13 | 238,253,431 (5.08 s) | 18,846,857 | 747,184 B | 4.75e-6 | [4 MiB](results/ares-v148-native-macos-arm64-model-decoder-8word-4m-2026-10-01.md) |
| 16 words | 18 | 330,317,018 (7.05 s) | 18,931,380 | 747,096 B | 5.58e-6 | [4 MiB](results/ares-v148-native-macos-arm64-model-decoder-16word-4m-2026-10-01.md) |
| 3 words | 4 | 73,132,846 (1.56 s) | 18,760,046 | 4,941,520 B | 7.44e-6 | [8 MiB](results/ares-v148-native-macos-arm64-model-decoder-8m-2026-10-01.md) |

The prefill column sums `decoder_step` forward calls at every prompt position; the implementation computes full vocabulary logits at each of those positions. The incremental column reports forward calls for outputs 1–99. Both exclude greedy selection, heap sampling, logging, loop overhead, and other application work; neither column is full token latency or throughput. The raw logs and prompt-specific ROMs are linked from each report. The same 3-word run on 8 MiB and all 4 MiB prompt lengths had no observed heap growth at prompt/decode step-boundary samples. These counters exclude linked image sections and stack, so they do not establish a complete peak. The decoder uses scalar CPU INT8 dots, fixed token-ID arrays, and no arbitrary prompt tokenizer or UI.

### Selected full-logit comparisons

Instrumented builds emit complete 8,192-entry vocabulary vectors for generated outputs 1, 50, and 100. The host reference stores vectors at matching decode states; the summarizer requires all 8,192 values, checks chunk coverage and positions, compares the top-two IDs, and reports absolute error. Each capture covers 24,576 scalar logits.

| Prompt | RDRAM | Max full-vector absolute error | 100 output IDs | Report |
|---|---:|---:|---:|---|
| 3 words | 4 MiB | 3.81e-6 | exact | [report](results/ares-v148-native-macos-arm64-model-decoder-full-logits-3word-4m-2026-10-01.md) |
| 3 words | 8 MiB | 3.81e-6 | exact | [report](results/ares-v148-native-macos-arm64-model-decoder-full-logits-3word-8m-2026-10-01.md) |
| 8 words | 4 MiB | 9.85e-7 | exact | [report](results/ares-v148-native-macos-arm64-model-decoder-full-logits-8word-4m-2026-10-01.md) |
| 16 words | 4 MiB | 2.86e-6 | exact | [report](results/ares-v148-native-macos-arm64-model-decoder-full-logits-16word-4m-2026-10-01.md) |

All selected full-vector top-two IDs match. The reported errors are observations, not a predeclared absolute/relative acceptance tolerance. The logging records are emitted outside the timed `decoder_step` region, but they affect final heap snapshots; use the diagnostic reports for numerical comparison, not as a production memory profile. These same-pack selected states validate the observed scalar path only, not every input or MLX semantics. A bounded same-runtime A→B→A replay and context-overflow check is complete in the lifecycle capture; arbitrary prompts and broader state-mutability coverage remain open.

The [A→B→A lifecycle capture](results/ares-v148-native-macos-arm64-model-lifecycle-hybrid-seed42-3word-boundary-2026-10-01.md) exercises three requests on one loaded runtime. Each prompt-plus-output count exactly fills the 128-token budget; A1 and A2 match across every output ID and selected full vector, with prompt B between them. A separate isolated probe accepts a finite `decoder_step` at position 127 and rejects position 128; the final emitted token at sequence position 127 does not trigger a subsequent forward call. A 129-token request is rejected before changing KV, convolution, prompt-ID, or logit buffers. The ROM and report are diagnostic: its static replay storage changes the memory profile. The staged full-decoder RSP path and the direct compact-INT8 readout candidate have both been measured; see below. The matched dense-GQA control has now run through the same direct-readout path; selected full-logit parity and physical N64+SummerCart64 calibration remain open before runtime or architecture conclusions.

### First full-decoder RSP comparison

A diagnostic synchronous staged INT8→INT16 RSP route now runs the frozen hybrid seed-42 decoder. With component profiling disabled, the same 3-word prompt and 100-token output matched the host reference exactly for both backends. Across 99 incremental `decoder_step` calls, the staged RSP median was **21,598,596 ticks** versus **18,784,074 ticks** for scalar CPU INT8: a **1.150× / 15.0% penalty** in this Ares pair. These are separate captures with identical model pack, reference, prompt, and 4 MiB map, not a combined same-run backend trial. The unprofiled [RSP report and raw log](results/ares-v148-native-macos-arm64-model-decoder-rsp-unprofiled-hybrid-seed42-3word-4m-2026-10-01.md) and [CPU report and raw log](results/ares-v148-native-macos-arm64-model-decoder-cpu-unprofiled-hybrid-seed42-3word-4m-2026-10-01.md) preserve ROM/log hashes and example text output.

The earlier profiled pair reports a larger 1.262× ratio because the instrumentation reads timers per RSP tile but brackets CPU loops. Use the unprofiled comparison for latency claims; the profile still points to repeated INT8→INT16 staging as the main staged-path cost, but its breakdown is not an unprofiled cost attribution. Direct compact-INT8 readout and full-decoder performance are summarized next. All timings are Ares guest counters, not physical N64 performance.

### Direct compact-INT8 readout

The direct route reads the compact 8,192×128 INT8 readout from RDRAM into the RSP path, expands weights in DMEM, writes all int32 dots to an uncached 32 KiB buffer, and keeps the ordered FP32 row-scale epilogue on CPU. The isolated configuration uses scalar CPU INT8 for every other projection. With full-vector logging and component profiling disabled, two direct-readout captures both measured **13,446,691 ticks** median across 99 incremental `decoder_step` calls and matched all 100 host token IDs. Two scalar CPU captures measured 18,784,074 and 18,780,943 ticks; the direct-readout median is **28.4% lower** than their mean. A staged-non-readout-plus-direct-readout capture measured 15,782,747 ticks, **17.4% slower** than direct readout with CPU non-readout projections. This supports advancing the direct readout while keeping the staged mixer/FFN route off in the current Ares candidate.

| Backend | Captures | Median incremental ticks/call | IDs vs host | Profile / vector logging |
|---|---:|---:|---|---|
| Scalar CPU INT8 | 2 | 18,784,074; 18,780,943 | exact | disabled |
| CPU INT8 plus direct INT8 RSP readout | 2 | 13,446,691; 13,446,691 | exact | disabled |
| Staged INT8→INT16 non-readout plus direct INT8 RSP readout | 1 | 15,782,747 | exact | disabled |

All use the same 3-word prompt, hybrid seed-42 pack, host reference, and 4 MiB Ares v148 configuration. The maximum top-two absolute logit error is 7.443e-6. Direct-readout setup, including the one-time readout cache writeback, took 134,317 ticks and is outside the per-step medians; the new int32 output buffer adds 32,768 B. The two direct-readout captures share ROM SHA-256 `e66957cfaeeb4fa612e5fcd2126f500521f747362a9ea020f59fdadd7b6709db`. The CPU captures use different ROM hashes: the earlier baseline predates extraction of the shared CPU dot helper, so treat the pair as same-route control across source revisions, not a bit-identical binary repeat. Each report records exact build artifacts and log hashes. These remain separate emulator captures rather than a physical console comparison. Reports preserve the generated text and raw evidence: [direct readout](results/ares-v148-native-macos-arm64-model-decoder-readout-only-direct-i8-readout-hybrid-seed42-3word-4m-2026-10-01.md), [direct-readout repeat](results/ares-v148-native-macos-arm64-model-decoder-readout-only-direct-i8-readout-repeat1-hybrid-seed42-3word-4m-2026-10-01.md), [CPU repeat](results/ares-v148-native-macos-arm64-model-decoder-cpu-repeat1-hybrid-seed42-3word-4m-2026-10-01.md), and [staged plus direct](results/ares-v148-native-macos-arm64-model-decoder-staged-nonreadout-direct-readout-hybrid-seed42-3word-4m-2026-10-01.md). A separate selected-full-logit diagnostic for the staged-plus-direct route compared 24,576 values with 3.815e-6 maximum absolute error; its vector-logging capture is numerical evidence only and is excluded from this timing table.

A direct-readout-only diagnostic then closed the bounded kernel and state checks: 16 weight rows across 8 signed-INT8 activation scenarios produce 128 row/scenario comparisons per run, repeated three times (384 comparisons). The fixture spans two eight-row tiles, rotates second-tile columns, includes a deterministic nonperiodic vector and two interior impulses, and checks pre/post-output canaries. An independent scalar INT64 oracle on the N64 CPU matched every RSP result; all three runs passed with maximum absolute dot 2,097,152. It remains a fixed arithmetic suite, not exhaustive coverage of the vocabulary head, API shapes, alignments, or activation quantization. A→B→A generated 363/363 host IDs exactly, the nine selected full vectors matched with 3.815e-6 maximum absolute error under the carried-forward 1e-5 gate, and position-127/128 plus overflow-buffer checks passed. See the [direct-readout lifecycle and exact-dot report](results/ares-v148-native-macos-arm64-model-decoder-direct-readout-lifecycle-full-logits-hybrid-seed42-3word-4m-2026-10-01.md). This gate remains fixed-fixture Ares evidence.

### Matched dense-GQA control

The frozen dense-GQA seed-42 INT8 pack now runs the same 3-word, 100-token, 4 MiB Ares decode route as the hybrid: CPU INT8 for non-readout projections and direct compact-INT8 RSP for the tied vocabulary readout. The dense pack is 2,003,024 B across 56 tensors. The decoder reserves 393,216 B of FP32 KV state, no convolution history, and 78,720 B of planned auxiliary workspace, for 2,477,200 B requested live allocation. The [clean unprofiled capture](results/ares-v148-native-macos-arm64-model-decoder-dense-gqa-direct-i8-readout-unprofiled-seed42-3word-4m-2026-10-01.md) matches all 100 host token IDs; its median incremental `decoder_step` is 14,060,279 guest ticks. The comparable hybrid direct-readout captures measured 13,446,691 ticks. These are Ares guest counters from separate captures and different frozen checkpoints, so they describe these implementations and trajectories rather than an architecture-caused speed ranking or physical N64 speed.

The dense result needs a numerical caveat. The [extended full-logit capture](results/ares-v148-native-macos-arm64-model-decoder-dense-gqa-direct-i8-readout-extended-full-logits-seed42-3word-4m-2026-10-01.md) compares 73,728 values at nine output positions and reports a 0.067192078 maximum absolute error, concentrated at ordinals 53–80; the vectors at 0, 49, and 99 are within about 2e-6. This exceeds the provisional 1e-5 gate even though every greedy ID matches. A dense scalar-CPU-readout capture emitted byte-identical selected vectors to the direct-RSP capture ([CPU comparison](results/ares-v148-native-macos-arm64-model-decoder-dense-gqa-cpu-extended-full-logits-seed42-3word-4m-2026-10-01.md)), localizing the difference to computation shared by those routes or the host reference, not the readout backend.

The [full-precision trace report](results/ares-v148-native-macos-arm64-model-decoder-dense-gqa-numeric-trace-0-56-seed42-3word-4m-2026-10-01.md) compares 14,592 host/Ares events (1,460,739 values) at positions 0–56. In the NumPy reference, Q/K match before the first observed FP32 mismatch: one position-0 layer-0 attention score differs by 2.98e-8. The first dynamic-INT8 code mismatch appears at position 56 in layer-4 FFN gate input 107, where values on opposite sides of a half-integer boundary round to −62 and −63. Scalar host reduction sensitivity runs move the first mismatch but retain exact 100/100 token IDs; they do not establish a canonical math path or prove that this crossing explains the later logit error.

Keep three gates distinct: fixed-trajectory execution and token parity pass; the selected full-logit comparison fails the provisional 1e-5 limit; canonical numerical parity is unresolved. GPT-6.1 Sol Medium reviewed the distilled trace and recommends calling this “numerical-path divergence, with the first observed dynamic-INT8 code divergence at a near-half quantization boundary.” Keep diagnostic traces out of timing claims. Astra is not needed unless the bounded numerical investigation exposes a difficult mechanism or the eventual architecture decision must reconcile conflicting quality, memory, and hardware evidence.

The native C fixed-prefix replay is now complete. Its three build variants each match all 54 expected prefix IDs and all Ares activation codes; contraction changes the first observed C/Ares FP32 difference from an FFN product to an attention score. See the [native C replay report](results/native-c-dense-gqa-numeric-replay-2026-10-01.md) and [harness](run_native_model_c_trace.py). This still does not select a canonical math contract. The follow-up is a complete, trace-only Ares capture of the p0 FFN math substeps; earlier attempts were stopped before completion and are not evidence.

This fixture executes only FFN projections and the SwiGLU boundary. It does not measure attention, convolution-state updates, token generation, one-format whole-model residency, cartridge I/O, or physical N64 performance. Separate deterministic edge fixtures exercise 20 exact fixed-scale values (including positive/negative half ties, both rounding branches, INT8 endpoints, and post-round saturation), a nonzero dynamic-scale vector, and an all-zero vector. Both memory maps report 11 fixed-scale ties, four expected clamps, two dynamic-scale ties, zero zero-vector outputs, and zero fixture mismatches. These tests establish the helper's finite-input cases, not unrestricted floating-point behavior or the full decoder contract.

## Provenance and limits

`rsp/rsp_vec.S`, `rsp/vec.c`, and `rsp/vec.h` adapt the `examples/rspqdemo` vector-transform sample from [DragonMinded/libdragon](https://github.com/DragonMinded/libdragon), checked out at `e356bf3f56f7afbf7e5246329562f145965cfdfc` and released under the Unlicense. The PI DMA asset is generated deterministically by `gen_pi_payload.py`.

Ares is the functional and emulator-counter environment, not a calibrated performance model. These logs do not predict physical N64 timings, SummerCart64 SD→cart→PI throughput, contention, concurrent overlap, or full-model tokens/s. Fixed 3-, 8-, and 16-word prompt fixtures now run for 100 tokens at 4 MiB, and the 3-word fixture also runs at 8 MiB. A bounded same-runtime replay and context-boundary gate passes for both scalar CPU and the hybrid direct-readout candidate under Ares. Stack-inclusive peak memory, arbitrary prompt handling, the canonical explanation of dense selected-logit divergence, and physical N64+SC64 calibration remain open. Compare group64/group32 or fixed-point fusion only if representative data show enough quality or cost headroom to justify them.
