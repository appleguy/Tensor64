# Streamed synthetic G3 decoder

`scripts/build_g3_stream_decoder_v1.py` invokes the pinned x5v6 pipeline with
an isolated source overlay. It replaces the dense resident input sections with
row-streamed input, loads synthetic rank128 factors, and runs the full CPU
oracle against the same factors. The guest serializes row PI reads against the
existing ring/SD chain and splits reads at 64 KiB; the Ares-only build executes
`p5_steady`, not the SD cases. It is not a trained checkpoint or a physical
timing result. The prior asset-only description below is historical.

Example (each output root must be new, private, and unique):

```sh
python3 scripts/build_g3_stream_decoder_v1.py --ctx 128 --text-pad 4096 --moe-gap 4:2128768 --output-root PRIVATE_BUILD_ROOT
bash benchmarks/n64/g3_champ16k_runtime_v1/run_step_check.sh PINNED_SOURCE
bash benchmarks/n64/g3_champ16k_runtime_v1/run_ares_check.sh PRIVATE_BUILD_ROOT/g5l2 PRIVATE_RUN_ROOT NEW_RUN_NAME
```

The Ares runner preserves and validates the SRAM envelope and compares all four
token IDs and logits CRCs to the full CPU oracle. It works around the generic
telemetry extractor rejecting the heldout-v6 schema; it does not convert the
run to physical evidence. The focused reader test models a pending PI transfer,
SD hold, PI reset and boundary split; the separate SD job test uses fake I/O.

The existing builder's memory estimate is explicitly unverified; actual linked
sizes are in the ELF/map and the guest emits allocation sizes and sampled heap
high-water. Emulator completion does not establish physical fit or performance.
The build-time CPU oracle uses 124 prompt prefill steps and compares four
teacher-forced decoder outputs; it is not a sustained autoregressive test.

## Trained export mode

`build_g3_stream_decoder_v1.py --trained-export EXPORT --trained-checkpoint
CHECKPOINT --g3-architecture ARCH --ctx 256 --g3-sustained-host` validates the
export against the checkpoint and architecture before consuming any assets.
Use a fresh private output root. The manifest lists source tensor names and
SHA-256 for the export sections; the existing build hashes describe the actual
staged assets, including any GEMV repacking or cartridge padding. The bank
remains external and its path and digest are bound in the manifest. Set
`T64_G3_ASSETS` to the generated `g5l2/build/obj/fsroot` when invoking the
CPU replay, and pass the full exported bank as its rows argument. Hash and ABI
validation do not prove checkpoint provenance or numerical equivalence.
The trainer-versus-oracle comparison remains required before deployment.

## Scheduled scaled-i4 GEMV tile: issue and traffic bounds

`--g3-rsp-gemv-sched` selects `rsp_scaled_i4_sched.S`. The measured
T-23 body is one 32-output × 64-input tile (2,048 MACs), four executions
of `.Lbatch_inner_block`; it **excludes** the prelude, DMA setup/waits,
command dispatch and final writeback. Counts and bounds describe this exact
instruction stream, not every possible mathematically equivalent kernel.

| Per tile, steady-state inner body | Count / ideal lower bound |
| --- | ---: |
| Vector arithmetic instructions (184 × 4) | 736; **736 cycles** at one VU instruction/cycle |
| VU roles per inner iteration | 96 nibble-unpack (`48 vand`, `48 vmudl`); 64 MAC (`4 vmudh`, `60 vmadh`); 24 scale, extraction and accumulation (`10 vsar`, `4 vaddc`, `4 vadd`, and 6 other) |
| Scalar-side instructions (34 × 4, including vector memory and transfers) | 136; 136 cycles if every one pairs with a VU operation |
| Vector DMEM instructions (18 `lqv` + 2 `sqv`) × 4 | 72 loads + 8 stores; 1,280 bytes, including next-block prefetches and intermediate outputs |
| Scalar scale loads (`lhu` × 4) | 4 loads, 8 bytes |
| Ideal vector DMEM path (128-bit/16-byte transfers) | at least 80 cycles for the 80 aligned vector transfers, ignoring scalar loads and contention |
| SP DMA, one K group | 1,024 bytes packed weights + 8 bytes scales; at least 129 cycles at the documented peak 8 bytes/cycle, excluding setup and contention |
| Emulator execution | 803 Ares cycles/tile; **9.10% above the 736-cycle issue bound** |
| Composite-nibble scratch body | 1,147 Ares cycles/tile; 344 more than the scheduled body (see scope below) |

The composite experiment packs two output rows into each byte and uses
separate composite and masked-low dot-product chains, because `vand` overwrites
ACC_LO. Its RSP body reconstructs both dots, subtracts the activation-sum
zero point, applies the same per-group scale/floor, and adds prior outputs.
It matched 10,059 tiles including both C references with the pinned Ares
equivalence engine. On the same T-23 profiler, excluding initial constant
loads and BREAK, it took 1,147 cycles (271 vector-result and 28 branch stall
cycles). Masking forces the low chain into eight-column chunks, each followed
by accumulator extraction and 32-bit partial summation; reconstruction and
two output scales add more work. This particular schedule is not competitive,
not a lower bound on all composite designs. The prototype assumes prearranged
scale/zero-point vectors and writes even/odd rows separately; packing those
inputs and converting its output to the production layout are not timed, so
the comparison favors the prototype. DMA and dispatch are excluded for both.
Scratch source and measurement: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-rsp-dualissue-pass6/proto_complete.py`
and `profile_complete.py`; no composite kernel is enabled.

The SP transfer also includes 128 bytes of activations per K group, amortized
across output chunks when cached (`K <= 8`), 4 bytes of sums per K group
(amortized across chunks), and a 128-byte output DMA per 32-row chunk
(amortized across K groups). Input is instead fetched per chunk when `K > 8`.
The body byte count excludes the four initial weight vector loads, eight
activation loads, initialization, and writeback; the final prefetch reads the
next in-DMEM block even when its value is not used. Thus these are separate
lower bounds, not an end-to-end command timing or a measured bandwidth claim.
DMEM is single-ported and SP DMA contends with local accesses, so its ideal
bound cannot be added to the issue bound without a calibrated contention model.

The existing kernel already launches the next 1,024-byte weight DMA to the
alternate `GV_W0`/`GV_W1` buffer before computing this group, and interleaves
unpack with MACs. Scale/round and accumulate semantics apply per K group;
keeping a raw accumulator across groups is not equivalent. The full two-command
overlay occupies 3,664 of 4,096 IMEM bytes. The T-23 whole-overlay ×2 loop
expansion needs 4,528 bytes (×4 needs 6,264), so those candidates do not fit;
the narrower permutation-domain weighted dependency floor is 795 cycles,
but is model-dependent rather than a universal lower bound. The 736-cycle
issue bound and the 803 Ares result are body-only; the physical sessions
reported with the opt-in also include all other runtime work.

Sources: SGI *Nintendo Ultra64 RSP Programmer's Guide*, Ch. 2 pp. 39–44
(SU/VU issue), Ch. 3 pp. 48–56 (DMEM), Ch. 4 p. 96 (DMA rate/setup):
<https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf>;
`codesign/rsp_superopt/search/frontier.md` and `bound.json` (Ares/body and
whole-overlay IMEM measurements). Neither emulator timings nor documented peak
rates are physical-console measurements.

## SD handoff and allocation boundaries

The row callback now fences the real two-phase weight chain, then runs a pending
existing `sd_service(true)` job while the chain remains stopped, and only
then reads its ROM row. This advances deferred SD work to token entry rather
than preserving overlap; it is not a performance measurement. A failed SD job
prevents the row read. The separate asynchronous BRAM policy fails closed if a
raw command is active: its command-completion/row-PI handoff is not yet proven.
`run_sd_jobs_check.sh` compiles the actual production `sd_token_start`,
`sd_service`, `sd_run_job`, and chain state machine with fake sector/PI
transport. It tests shared/expert phase completion, SD hold, successful eight
sector job, resume and failure; it is not a hardware test. Ares skips SD.

The production SOL11 path is not the newer packer's 128-byte format, despite
both having a four-slots-per-sector variant. SOL11 uses eight independently
hashed tables (four bigram and four trigram), 64-value INT4 rows encoded in
32 bytes plus BE FP16 scale, and a fused 1024x512 K/V projection plus gated
fusion. ROWS12 instead packs fifteen 34-byte rows per sector. The existing SD
Engram packer/driver default is a keyed/fingerprinted bigram slot, 16-byte
metadata plus 112 INT8 values, with a different hash and lookup contract.
Neither copying slots nor treating one as an eight-head embedding preserves
coverage or fusion. A checkpoint-bound full-table export, index/hash and
fusion contract remain unresolved; no synthetic or prompt-only bank is a fix.

### RDRAM and cartridge accounting (prior ctx128_l / ctx256_d builds)

These are linked or declared byte counts, not a simultaneous measured peak.
The two ELF PT_LOAD memory sizes are 392 + 1,200,552 / 392 + 1,594,344;
this includes all linked code, data and BSS. `state` occupies 511,888 /
866,192 inside that static total, **including** KV, activations and logits;
`stream` is 7,552 / 14,080 also inside it. The 320-byte input row staging,
4,096-byte SD sector buffer, Engram scratch and static telemetry are likewise
subsets of the ELF, not additional allocations. Some compiler-dead buffers
may be absent; sizes are from these exact linked ELF symbols.

The independent guest heap allocations have these declared payload sizes:
compact resident 34,880 / 67,648; rank factors 1,089,792 both; three-slot
weight ring 4,136,064 both; three logits snapshots up to 196,608 both;
Engram fused K/V 264,192 and norms 4,096; trace (32,768 + 2,048 events x
8 bytes) 278,528; dot output plus guards 65,664. Resident/factors/ring/snapshots live
per case; Engram/trace/guard span cases. The raw 4,096-byte norms input is
not freed in this path and overlaps its 4,096-byte converted buffer. Allocation alignment, allocator
metadata, DFS/libdragon/display/I/O, stack and any further temporary or
checkpoint-specific allocations are not represented by adding the payloads.
Sector buffers are RDRAM; no additional row cache is claimed. The alternate
SC64 SD driver declares a 65,536-byte *cartridge* staging area at
0x13f00000, not RDRAM; the current SD jobs do not allocate it. That address
lies inside both existing ~66.7 MB ROM images, so it cannot be used as a safe
staging reservation without a checked non-overlapping layout. SD bank capacity
is on MicroSD and is not cart/RDRAM; its final trained extent is unknown.

Prior Ares p5-only sampled highwater was 7,471,080 / 7,897,640 bytes;
the historical strict tier is 7,597,480 and stretch tier 8,357,228 bytes.
Those samples are not a complete lifetime peak, do not cover SD, and do not
establish physical deployment fit in either tier. Final checkpoint KV, bank,
index, row cache, staging and overlapping allocations must be remeasured.

---

# G3 input and head boundary — incomplete runtime

This is a synthetic, UNCLEAN asset-and-arithmetic increment for T-70. It does
not build a ROM and does not bind either helper into `e_step`. Nothing here
proves guest memory fit, SD behavior, or N64 timing.

The adapter converts the pinned 16K resident embedding tiles into independent
272-byte rows: 256 bytes of low-nibble-first i4 followed by eight big-endian Q15
scales. A row contains the same codes and scales as the original tile; eight
rows share each original scale but each emitted row has its own copy. Generate
rank-128 A (128x512) and B (16384x128) with the existing synthetic `rand_mat`
and pinned tile format; neither factor is derived from a dense head. The
manifest binds the resident, source files, seed, and all output hashes.

`input_row.h` decodes one already-loaded row. `rank_head.h` composes the
backend's GEMV, existing activation quantizer, and second GEMV, preserving Q6
rounding and first-index tie behavior. The caller must supply aligned buffers,
the backend, and the final-normalized quantized input. `host_asset_check.c`
compares every row and scale to the pinned SOL5 kernel, verifies all A and B
Q6 outputs against independent scalar arithmetic, and checks composed head
outputs. It does not run the full decoder or establish guest correctness.

Reproduce with the pinned failed diagnostic's resident as input; the adapter
creates a new directory exclusively under the private runtime-binding root:

```sh
python3 scripts/build_g3_champ16k_runtime_v1.py --resident /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/build_g3_champ16k_ctx128_v1/g5l2/build/obj/fsroot/x5_resident.bin --output /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/assets_v2
```

The host checker uses Apple Clang `-mcpu=native` on the M2 Ultra, the pinned
SOL5 kernels, and F704/G5/R2/E10/F640/A2/16K defines. Its exact invocation was:

```sh
bash benchmarks/n64/g3_champ16k_runtime_v1/run_host_check.sh /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/build_g3_champ16k_ctx128_v1/g5l2/source /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/build_g3_champ16k_ctx128_v1/g5l2/build/obj/fsroot/x5_resident.bin /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/assets_v2
```

The result is retained as `assets_v2/host_check.txt`.

Remaining: stage a row through DFS/PI with correct cache and 64 KiB boundary
handling and coordination with the x5v6 PI/SD scheduler; retire the dense
resident table; bind A/B and this head into the guest and a full CPU oracle;
emit allocation/free telemetry and actual pointer-derived sizes; resolve and
check I-cache placement; build both contexts and run sequential ares smokes.
Do not assume a direct DFS read is safe during the existing SD/PI chain.

### SOL11 full SD extents (synthetic proof)

`codesign/tools/build_sd_engram_bank.py --sol11-checkpoint MODEL --sol11-table
TABLE ... --output BANK` packs exactly eight complete 34-byte-row files, in
order-two then order-three head order, into the existing SOL11 guest's 128-byte
slots and contiguous LBA 8192..270355 extents. The JSON index binds each input
and the bank to SHA-256 and rejects incomplete tables and scales the guest
would rewrite. Binding supplied rows to a model hash is not proof that they
came from that model; independent checkpoint-export provenance is still needed.
`--sol11-synthetic` generates all rows using a PRNG seeded by MODEL SHA; those
rows are **untrained**, not recovered from model weights. Existing generic
128/512-byte packer behavior remains separate.

`run_sd_jobs_check.sh BANK BANK.tables` executes the actual guest token lookup,
SD job and chain with file-backed mock transport; it checks source rows for
contexts hashing to the first and last row of all eight extents as well as
slot/sector boundaries and ordinary contexts. `sd_bank_rows.c` uses the same
guest lookup to extract 4x8 rows for the existing G3 full-decoder
`host_engram_replay`; its inputs are teacher-forced, not sustained generation.
These are host checks, not physical SD evidence. The G3 staged SOL11 header uses sentinel 16384, outside its 16K vocabulary;
old non-G3 builds retain their original 8192 sentinel. A trained export must
use the identical G3 hash, table geometry and sentinel contract. Past SD probes accessed arbitrary LBAs on a declared FAT/exFAT
filesystem read-only; that does not establish that those sectors are a
Tensor64-owned writable bank or permit replacing them.

A subsequent **read-only physical layout inspection** used the previously
measured SD-tail ROM (SHA `eff62ee188d7bf6fcb37c33f52d812a85d9f5011b6b4129c9ffaf5f34ecebc1f`)
under `sc64_session`, then parked. It reported an MBR FAT/exFAT-type partition
at LBA 2048..250347519, which includes the entire proposed raw bank extent.
This does not identify ownership of any filesystem clusters or establish that
these LBAs are safe to overwrite. No SD write was attempted. The run was
intentionally stopped after geometry; the full tail benchmark is incomplete,
and its diagnostic cart-staging comparison also reported a mismatch. Raw
output and pinned inputs are private; neither event is an SD-bank decode pass.

The G3 wrapper accepts `--g3-sd-base LBA` as a compile-time **contiguous**
bank extent (default 8192). It stages the same configured hash header into
the guest and host replay and writes the actual base, end and sentinel to its
manifest. It rejects overflowing LBAs and the incompatible ROWS12 mode. The
file must be independently proven contiguous and its exact physical base
verified; changing a build parameter does not allocate storage. File-backed
production job tests exercise base 8192 and 1000000, including token 8192 vs
the 16384 missing-context sentinel. Trained banks require matching export.

A later authorized physical filesystem pass listed `/` and `/tensor64`, then
scanned exFAT's allocation bitmap with FatFs: 128,100,204,544 bytes free,
well over twice the 134,227,968-byte bank. It uploaded only the explicitly
named synthetic/untrained bank into `/tensor64`; no raw-sector write was used.
The file has a FAT chain, not NoFatChain: all 1,025 cluster links were checked,
yielding 13 physical extents. A full physical `cart_card_rd_dram` readback
(the same read routine used by `sd_run_job`) matched the source bank SHA-256.
Raw logs, extent list and ROMs are under Tensor64-Private/working. `--g3-sd-extents
JSON` accepts a checked, nonoverlapping full-coverage list of `[LBA, sectors]`
pairs and maps the guest's logical sector before each job. `--g3-physical`
requires that explicit list and builds only the SD-hold case; it is not an
emulator build and does not imply physical fit or a successful decode.

The physical ctx128 SD-hold case subsequently completed on SC64: its four
teacher-forced timed-token IDs and full-logit CRCs, source-bank rows, and four
Engram intermediate CRCs all match the full CPU replay. Prefill is the existing
non-SD control path; this is not a sustained-generation or trained-model
claim. The legacy capture verifier initially reported failure because it
assumed a fixed contiguous 8192-based bank and did not set the G3 replay asset
path. `verify_physical.py BUILD CAPTURE NEW_OUTPUT` revalidates the preserved
CRC-checked SRAM capture with its manifest extent map and G3 assets, retaining
the legacy verifier's other checks; that revalidation passed. The original
failure receipt is preserved. `compare_physical.py` independently checks the
logged rows against source-bank extraction and compares token/logit and Engram
CRCs with the precomputed host replay.

### Sustained synthetic SD generation, physical SC64

The `--g3-physical --g3-sustained --ctx 256 --g3-sd-extents JSON` build
consumes 128 prompt tokens and 127 generated tokens, reading and applying the
full synthetic SOL11 SD bank on **each** consumed token, and produces 128
free-running greedy outputs. The ctx256 staged pinned KV writer uses the
configured head/scale stride; the fixed-128 RSP attention overlay is invoked
in two segments and its value partials are combined. `--g3-sustained-host`
uses the same corrected writer and full bank in the CPU replay. The legacy
ctx256 replay produced before this stride fix is invalid.

Five independent physical sessions all matched the corrected full CPU replay
for every generated ID and full-logit CRC (640 comparisons); each reverified
all 13 extents and the full bank SHA-256, then parked. ROM SHA-256
`7fc8f6470e1c1c3fca6a49a7f90f3f842801de1329764ed6a4cc88e7b3c05099`;
bank SHA-256 `37fdd615459f581a40d005395e6fa5351a50acf6f67e79b0b55a8f74a5f52cb7`.
The bank's synthetic checkpoint binding was created from the ctx128 build;
the ctx256 model binary SHA differs, although its weights, input/head
factors and prompt assets were checked identical. This is not a trained model.
Raw captures, CPU replay and `summary5.json` are under
`Tensor64-Private/working/g3_synth_champion_v1/runtime_binding/`, in
`g3_sustained_physical_ctx256_trial{1..5}_v13` and
`g3_sustained_physical_ctx256_v13`.

Across the 640 generated tokens: **1070.155 ms/token mean**, range
999.386–1085.540 ms, population standard deviation 9.415 ms; the L110 control
is 478 ms/token. Nonoverlapping per-token means are 1002.321 ms in
instrumented model stages plus Engram, 6.729 ms SD job, 0 ms SD PI-arbitration
wait, and 61.105 ms residual. The instrumented stage bucket includes RSP/PI
waits, not just pure compute; the residual includes uninstrumented compute,
DMA stalls and scheduling. Token CRC and logging are outside these clocks.
SD job plus arbitration is about 0.63% of total, so an async BRAM handoff is
not needed for this demo on this measurement. The sampled RDRAM high-water
was 7,697,896 bytes in each run, above the 7,597,480-byte strict threshold;
this sampled figure is not a proof of deployment fit.

Centered row-pair GEMV is the default (`--g3-rsp-gemv-paired` also
selects it explicitly; `--g3-rsp-gemv-legacy` selects the old layout). It repacks streamed matrices, rank-head factors, and the fused
Engram projection without changing their size or scale order; the CPU replay
retains legacy-format weights. It is incompatible with the legacy dense
`--overlap` and CPU GEMV split; these options select the legacy layout
automatically. Tile epilogue supports the paired layout. The linked RSP overlay is 3,808 IMEM bytes. Two synthetic
physical runs passed 128 IDs/CRCs at 858.906 ms/token each; see SPEED_PROFILE.md.

`--g3-ffn-tile` additionally applies the fenced epilogue to shared gate/up
in the expert-overlap path; it requires `--g3-ffn-expert-overlap` and
`--g3-tile-epilogue` and is enabled by default for guarded physical sustained builds. See SPEED_PROFILE.md.
### Lean sustained default

Physical non-debug `--g3-sustained` builds now enable the lean scheduled
attention, paired GEMV and tile epilogue, expert overlap with tiled shared
FFN, split ring retirement, input cache and PI input priority, plus the
per-token heap/stack boundary guard. Attention uses 1,024-byte alignment (and
the resulting link layout); `--g3-no-attn-align1024` restores 4,096-byte
alignment. `--g3-legacy-runtime` keeps the previous
opt-in behavior. For the ctx256 synthetic binding, use `--text-pad 22528`
with the architecture, trained-router intermediate and SD extents as before;
other link layouts require their own memory and exactness validation. This
is a synthetic workload, not a trained-model result. The guard detects
boundary corruption at token checks; it is not a worst-case stack/heap proof.

The components can be disabled with `--g3-no-ring-regions`,
`--g3-no-ffn-tile`, `--g3-no-tile-epilogue`,
`--g3-no-ffn-expert-overlap`, `--g3-no-input-priority`, or
`--g3-rsp-gemv-legacy`. Disabling either FFN-tile prerequisite also disables
the automatic FFN-tile default. Other link layouts and opt-outs need their own
I-cache and memory validation. See SPEED_PROFILE.md for physical results.

The opt-in `--g3-resource-sample` build emits a coarse, perturbing resource
sample diagnostic; `resource_trace.py` converts its guest USB log into Perfetto
point events. This is not a per-command edge trace or an unbiased utilization
measurement; see the pass 27 section of `SPEED_PROFILE.md` for coverage,
limitations, and the exact physical capture.
