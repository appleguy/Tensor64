# L110 resident census and overlay decision

**NO-GO for CPU code overlays on this build.** Identifiable boot/calibration
payload is **41,304 B**. Keeping a shared, 64-byte-aligned phase slot requires
at least **39,680 B**, saving at most **1,624 B** before DSO overhead. Even the
deliberately excessive bound of **236,903 B** is below the **262,144 B** gate.
No loader, DSO, runtime modification, console run or performance claim is made.

## Scope and provenance

This is the explicitly requested **L110 `hw_run_engram_v2`** baseline: V8192,
D512, FFN1024, three physical layers, four loops, context128, rank128. The live
[T-13 physical acceptance task](https://mac.local/T/issues/T-13) instead requests
a **16K** student and remains a different target. Do not apply these byte totals
to that future ROM. This discrepancy does not require inventing a new build.

Private input root: `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/`.
Use `build_v2/build/obj/` for ELF, map, microcode ELFs and DFS assets, and
`hw_run_engram_v2/` for the captured ROM/ELF, manifest, SRAM and strict receipt.
The generator verifies captured/build ELF identity, ROM, weights, prompts,
compact Engram table and SRAM against the saved manifest/strict hashes.

| Record | Short identity | Interpretation |
|---|---|---|
| Captured ROM | `5fe665d4` | 8,467,468 B; source of the physical receipt |
| Captured and linked ELF | `7f0d1dc3` | Matching executable, target DWARF and map |
| Manifest build HEAD | `97f61e7d` | Predates integration; insufficient source pin alone |
| Matched source commit | `6aed37e7` | All 22 source-file digests in the manifest verified against this commit |
| Physical receipt | `e2e_strict.json`, schema e2e decoder | 197 post-token heap samples; HWM 7,226,072 B |

Full machine-readable identities, source locators and input hashes are in
`census.json`; no private binaries are copied into this directory. File groups:
`main.go`, `main_test.go`, `go.mod` reproduce/check the analysis; `census.json`
contains its inventory; `capacity.json` and the 16 small scenario ledgers retain
the calculator inputs/results. These are durable aggregate evidence.

## Byte reconciliation

| Component | Bytes | Evidence |
|---|---:|---|
| Allocated ELF sections | 272,072 | ELF `SHF_ALLOC`; all mapped input sections, excluding discarded/debug sections |
| Vector/inter-section gaps | 640 | Address coverage through `__bss_end` |
| Stack reservation | 65,536 | Measured nonheap minus ELF span; agrees with libdragon stack policy |
| Named heap requests | 6,886,580 | Verified blobs, target DWARF and linked allocation instructions |
| Remaining runtime/allocator/alignment costs | 1,244 | Measured heap minus named requests; explicitly unattributed |
| **Accounted total** | **7,226,072** | **Exact reconciliation with saved physical HWM** |

The independently reconstructed total before the residual is **7,224,828 B**,
only **0.0172%** below the receipt, within 1%. The residual is not treated as
recoverable. Heap peak is 6,887,824 B; nonheap is 338,248 B. This is sampled
allocator accounting, not a stack-use measurement or a bound on boot/DSO-load
transients. No new measurement was taken.

### Linked sections by group

All values below are exact map contributions. Data combines `.data/.sdata`;
BSS combines `.bss/.sbss`. `census.json` retains the separate sections, object
names, input-section/symbol names, addresses and original map line locators.

| Group | Text | Rodata | Data | BSS | Other | Total | Liveness / recoverability |
|---|---:|---:|---:|---:|---:|---:|---|
| libdragon runtime | 49,480 | 2,254 | 441 | 2,433 | 408 | 55,016 | Resident/mixed: ISR, DMA, DFS, rspq, debug and exceptions; no safe wholesale unload |
| libdragon text/graphics | 6,880 | 2,468 | 25 | 300 | 0 | 9,673 | Crash-reachable console/graphics/sprite/display/surface objects; keep resident |
| libc/libm/system | 68,004 | 2,120 | 2,146 | 669 | 36 | 72,975 | Memory manager, FP, stdio and system support; resident/mixed |
| Crash recovery / AUX | 1,888 | 0 | 1 | 52 | 0 | 1,941 | `crash_recovery.o`, `sc64aux.o`; resident-hot |
| Harness/control/telemetry | 6,592 | 16,090 | 68 | 34,238 | 0 | 56,988 | `main.o`, `hardware_telemetry.o`, including `.bss.hw_log`; used between tokens and on failure |
| Model hot path | 19,232 | 152 | 120 | 0 | 0 | 19,504 | `e_step`, attention/GEMV/quantization, backend callbacks; resident-hot |
| Model boot | 1,664 | 0 | 0 | 0 | 0 | 1,664 | `.text.load_asset`, `.text.e_model_load`, `.text.e_model_set_engram_tables`; phase-exclusive candidate |
| Calibration | 704 | 24 | 0 | 38,912 | 0 | 39,640 | `.text.cpu_gemv/cpu_key/cpu_val`, `.rodata.e_cpu_backend`, `.bss.ref_q6.2/kref.1/vref.0`; phase-exclusive candidate |
| RSP source images | 0 | 0 | 14,364 | 0 | 0 | 14,364 | Two model overlays plus rspq/crash images; resident source for existing switching |
| Linker fill/metadata | 36 | 164 | 43 | 64 | 0 | 307 | Accounted, not a functional module |
| **Allocated total** | **154,480** | **23,272** | **17,372** | **76,668** | **444** | **272,072** | |

Tokenizer encode, tokenizer decode, project Markdown/text renderer and menu
are **0 B**: the complete linked inventory contains none. `prompts.bin`
contains token IDs; decode logs IDs and CRCs. The linked libdragon crash console
above is a separate real cost. Do not import sizes from the dirty standalone
`Markdown-Renderer` sources into this executable.

### Heap, tensors and buffers

| Request | Bytes | Symbol/section source | Liveness |
|---|---:|---|---|
| Weight blob | 6,384,384 | `load_asset("weights.bin")`, actual rounded blob | Resident-hot; 60 directory entries inventoried separately |
| Pretokenized prompts | 128 | `load_asset("prompts.bin")` | Prompt/calibration/benchmark lifetime; no tokenizer code |
| Model object | 76,260 | Target DWARF `sizeof(e_model)` | Resident-hot, including copied norms and RoPE tables |
| State object | 215,456 | Target DWARF `sizeof(e_state)` | Resident-hot; every field offset/size retained |
| RSP raw dots plus guards | 65,664 | `guard_mem`, `DOT_BYTES + 2*GUARD_BYTES` | Resident-hot; shared by GEMV and attention |
| Compact Engram map | 8,496 | `g_engram_map`, 1,062 entries × 8 B | Resident-hot lookup mapping |
| rspq low-priority queues | 4,096 | `rspq_init_context`, 2 × 512 words | Resident while rspq runs |
| rspq high-priority queues | 1,024 | `rspq_init_context`, 2 × 128 words | Resident while rspq runs |
| rspq RDP buffers | 131,072 | Linked `rspq_init`, 2 × `malloc_uncached(65536)` | Allocated even for this headless workload; no overlay recovery counted |
| Runtime/allocator residual | 1,244 | Receipt minus above requests | Unknown subdivision; zero recovery credit |
| **Heap total** | **6,887,824** | | |

The state includes **104,448 B KV** (`kc/vc/ks/vs`), **65,536 B logits/Q6**,
**640 B Engram prefetch**, **6,144 B Engram vectors**, **1,024 B rank-head
workspace**, and **37,664 B** other activations, attention workspace, history,
metadata and padding. These are subviews of the state, not additional allocations.
The 78,860 B compact Engram table remains in cartridge ROM; only its address map
and fetched rows consume the named RDRAM allocations. No SD-resident table is
present in this build.

## Native overlay plan and rejection

The only defensible CPU candidates are a boot module (1,664 B identified
payload) and a calibration module (39,640 B). The logical shared region is
`align64(max(1664,39640)) = 39,680 B`. Both modules' combined baseline payload is
41,304 B, so overlap saves **at most 1,624 B** before metadata, relocation,
symbol tables, alignment and temporary load storage. If both modules are closed
before decode, the more optimistic steady-decode payload release is **41,304 B**.
Neither number is a guaranteed measured net saving.

Hypothetical load points, if a later distinct target warrants revisiting:

1. Resident startup calls `dlopen("rom:/boot.dso", RTLD_LOCAL)` and resolves a
   narrow entry point with `dlsym`. Boot fills resident model/state objects and
   loads persistent DFS blobs. Close boot before calibration.
2. Load `rom:/calibration.dso`, run the existing CPU/RSP canaries, wait for RSP
   completion, discard all module function/data pointers, then `dlclose` it.
3. Decode uses resident `e_step`, RSP callbacks, IRQ/AUX handling, heap manager,
   logging and crash recovery. **Zero CPU DSO load/unload operations per token.**
   No callback or ISR may point into a closed module. A future prompt/render/menu
   module would run only between decode sessions; these groups are absent here.

Use installed libdragon `dlfcn.h`, `dso.ld` and `n64.mk` DSO rules exclusively:
`-mno-gpopt -DN64_DSO`, emitted relocations, native `n64dso` conversion and the
export-symbol/MSYM tooling. The installation is
`/Users/tech/.local/share/n64-toolchain/`; the pinned `trunk-e356bf3f56f7`
libdragon corpus provides `src/dlfcn.c` and `src/rspq/rspq.c` implementation
references. Source-reference behavior is not a measured cost for these modules.

`dlopen` has no caller-provided arena/address parameter. The 39,680 B region is
therefore a **logical mutually exclusive heap budget**, not a promised fixed
address or native allocation cap. Close before opening; count loader residency,
symbol tables and transient peak separately. Native loader relocation/cache
maintenance must remain responsible for newly loaded executable code. No custom
loader, allocator hook or fixed-address workaround is proposed.

The no-go bound is stronger than these small candidates: take the **entire
272,712 B image span**, then subtract only **19,504 B model hot path**, **1,941 B
crash/AUX** and **14,364 B RSP images**. Even granting recovery of **every other
runtime, allocator, graphics, harness, vector and padding byte** with zero
loader cost yields **236,903 B**, 25,241 B below the gate. Heap tensors, active
queues and stack reservation are not phase-exclusive code payload. Removing
unneeded runtime buffers would be a separate change, not this overlay plan.

## RSP and the T-14 tier model

| Overlay | RDRAM image | IMEM image | DMEM image | DMEM BSS | Saved state already within image |
|---|---:|---:|---:|---:|---:|
| `rsp_scaled_i4` | 7,008 | 3,696 | 3,312 | 0 | 2,688 |
| `rsp_attention_kv` | 5,744 | 2,368 | 3,376 | 0 | 2,816 |

Each ELF includes a **648 B IMEM common prefix** and **512 B DMEM common
prefix**. Per-image maxima fit separate **4,096 B IMEM** and **4,096 B DMEM**
tiers; do not sum both overlays into either local memory. RDRAM additionally
holds 1,160 B rspq-common and 452 B crash microcode images, giving 14,364 B total.
Symbols `_ovl_text_start`, `_ovl_data_start`, `_RSPQ_SAVED_STATE_START/END` and
the linked `rsp_*_text/data_start/end` delimit these bytes. RSP images remain
resident in RDRAM because rspq reloads them and preserves their state.

The successful backend schedule reconstructs **262 RSP work commands/token**:
70 scaled GEMVs and 192 attention commands. Each of 12 layer applications
changes scaled → KV → scaled; Q/K/V, O/G/U/D, Engram and head operations within
the same overlay do not add transitions. Thus **24 application-overlay
transitions per steady decode token**, with zero added CPU DSO switches.
Queue-internal flush/wait commands are excluded. **This is source-derived
ANALYTIC counting, not a physical switch measurement**: the saved SRAM receipt
contains no such counter and this task forbids console access. The no-go decision
does not depend on an unmeasured switch latency. If the gate is interpreted to
forbid even existing rspq switches, this build also fails that literal gate;
there is still no reason to build another loader.

The VR4300 **16 KiB, 32 B-line I-cache** is a cache of resident RDRAM code, not
additional allocatable RDRAM. The aggregate model-hot text is 19,232 B; this is
not a measured simultaneous working set or a proof of misses. No hot-set or
D-cache-pressure improvement is claimed. RDRAM HWM remains the maximum of live
regions plus static reservations, not the sum of mutually exclusive local-memory
images. Cartridge ROM is **8,467,468 B**; no SD allocation is inferred. These
separate tiers/lifetimes follow [T-14 layout design scope](https://mac.local/T/issues/T-14).

## Capacity at the stretch tier

The existing `t64calc` ledger sets stretch to **8,357,228 B**, leaving **1,131,156 B**
above the measured baseline. `capacity.json` preserves all 16 invocations and
results. Alternatives below are **independent memory arithmetic**, not simultaneous
allocations, executable geometry validation, quality predictions or timing claims.

| Saving scenario | Saved B | Extra context positions versus baseline | Extra RDRAM row-cache slots | Extra 64-rank head blocks | Extra resident experts |
|---|---:|---:|---:|---:|---:|
| Retained shared phase region | 1,624 | 1 | 25 | 0 | 0 |
| Both phase modules closed | 41,304 | 33 | 626 | 0 | 0 |
| Deliberately excessive bound | 236,903 | 189 | 3,590 | 0 | 0 |

Units are **1,252 B/position** (816 B KV + 48 B attention workspace + 4 B
history + 384 B loaded FP16/FP32 RoPE copies), **66 B/cached Engram row**,
**281,216 B/64 head ranks** (tiled INT4/Q15 plus head workspace), and a lower
bound of **792,576 B/resident FFN1024 expert** (weights only; excludes a new
router). Rank granularity is 64 because this backend requires columns divisible
by 64. Context expansion needs fresh DMEM/kernel and context-limit validation;
the current executable still has context128. Engram rows already on cart/SD do
not become additional cartridge capacity when RDRAM is reclaimed. Streamed
experts likewise require a staging/liveness budget, not a whole-resident-expert
division. These deltas subtract capacity already available without overlays.

## Reproduce and verification

On the detected Apple M2 Ultra / Darwin arm64 host, build only the analysis tool
with Go 1.27.3 and `GOARM64=v8.6`. Scratch/cache/binary stay on visible NVM:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/overlays_v1/census
export GOCACHE=/Volumes/NVM/AI_Agent_Runtime/tmp/T28-census/go-cache
export GOTMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp/T28-census
export TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp/T28-census
export GOARM64=v8.6 CGO_ENABLED=0
go test ./...
go vet ./...
go build -o /Volumes/NVM/AI_Agent_Runtime/tmp/T28-census/census .
/Volumes/NVM/AI_Agent_Runtime/tmp/T28-census/census -output .
```

`-assets`, `-repo` and `-calculator` can relocate the inputs. Defaults use the
private input root above and `/Volumes/NVM/AI_Agent_Runtime/tmp/T21-t64calc/t64calc`.
The calculator source is `tools/t64calc/`; no new calculator implementation was
introduced. Tests reject discarded/debug counting and overlapping inputs and
check wrapped map records/gaps. Real-input execution checks identities, all
source hashes, target ABI, non-overlapping section coverage, exact struct sizes,
allocation instruction constants and independent reconstruction error below 1%.
The native analysis binary's build metadata confirms Darwin/arm64/v8.6; its SHA
implementation includes ARM SHA2 instructions. No target ROM was rebuilt.
Tests and vet passed. A second real-input execution into a separate scratch
directory reproduced all 18 generated JSON files byte-for-byte.

Remaining evidence limit: an on-console RSP switch counter and DSO load/cache/
interrupt cost are unavailable. They are unnecessary to reject this baseline
under the byte threshold. A future materially larger **16K** runtime needs its
own ELF/map/receipt census before changing this decision.
