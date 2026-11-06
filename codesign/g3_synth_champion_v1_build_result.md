# G3 synthetic champion build attempt — blocked

Scope: T-66, CPU builds and ares only. No SC64 access, GPU job, training, or
physical measurement. Canonical HEAD observed after the attempts: `f231d0c7`; the builder itself stages
the SOL5 decoder from `8e73370`. All results are synthetic/UNCLEAN, with no model
quality or clean-data claim.

The existing path **does not yet build the requested champion**. Both native
diagnostic ROMs contain G5L2/D512/shared704/E10/F640 and a **dense resident 16K
tied input/output table**, not the requested streamed input plus rank128 head.
Both ares guests fail `core_buffer_alloc,bytes=4136064`, write
`STATUS,heldout_x5_v6,failed`, and save `SAVE_DMA_COMPLETE,RUN`; neither writes
DONE. The runners time out after 60 seconds and return 1. The guest records,
not those exit codes, establish failure.

## Durable evidence

Private root: `/Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/`.
Build directories below are relative to that root; they follow the existing
builder's private-output convention. `roms.sha256` contains full ROM SHA-256s;
`evidence.sha256` covers the cited output groups. These short digests resolve
through those manifests.

| Context | Diagnostic ROM | SHA-256 prefix | Embedded build ID |
|---|---|---|---|
| 128 | `build_g3_champ16k_ctx128_v1/g5l2/x5v6_g5l2.z64` | `3f1e5db85b43` | `t64rom1:x5v6g5l2realmoe10f704c5b7b96c76c88a757c` |
| 256 | `build_g3_champ16k_ctx256_v1/g5l2/x5v6_g5l2.z64` | `56f5a56afed2` | `t64rom1:x5v6g5l2realmoe10f70454b801b0ba2b76edfc` |

Per build: `x5v6_g5l2.elf`, `build/obj/e2e_decoder_v1.map`,
`build/obj/fsroot/`, and `icache_alias_check.txt` survive. Both builders return
1 after ROM/ELF creation because `t64_quantize_act:lrintf` aliases. No manifest
or successful build receipt was emitted. This alias is separate from the
memory failure and is not evidence against the proposed streamed champion.

Guest logs: `ares/g3_ctx{128,256}_dense_diagnostic/`.
Host stdout/stderr: `ctx{128,256}-{build,ares}.{stdout,stderr}.log`.
Machine-readable map/asset audits: `ctx128-audit.json`, `ctx256-audit.json`.

## Real linked image plus requested heap

`scripts/audit_g3_synth_champion_v1.go` reads the actual big-endian MIPS ELF,
cross-checks `__bss_end` against the real linker map, reads all ten MoE layer
directory entries, and checks resident-section sizes against context/vocabulary.
Real BSS arrays are included; no synthetic NOBITS reservations are introduced.

| Context | HOST static prefix through BSS | ANALYTIC known co-live heap payload requests | ANALYTIC lower bound on total requested bytes | Excess over 8,357,228 B | Excess over physical 8,388,608 B |
|---|---:|---:|---:|---:|---:|
| 128 | 1,191,688 | 8,883,840 | **10,075,528** | 1,718,300 | 1,686,920 |
| 256 | 1,585,480 | 8,916,608 | **10,502,088** | 2,144,860 | 2,113,480 |

These are lower bounds on requests, **not measured high-water**: the ring was
never successfully allocated. The inventory excludes display allocation,
stack, allocator overhead/fragmentation, DFS/RSP runtime heap and full SD-case
lifetimes. The later three steady-state logits snapshots add another 196,608 B.
The JSON itemizes every included heap request. Do not add KV separately: it is
already in the real static `state` array.

Each diagnostic's resident table has 4,227,072 B of dense 16K codes/scales.
`x5v6_common.h:load_asset` allocates the whole resident file; `x5v6_main.c`'s
`read_resident_x5` requires its five-section ABI and binds `model.emb` to it.
The staged `e_step` uses that matrix for both input and full-vocabulary output.
Removing it would leave both operations without weights. No retirement flag,
row-stage loader, or rank128 head hookup exists in this pinned build path.
The current checkout's separate decoder/probe factor code is not what this
builder stages. The exporter also explicitly requires vocab8192/head_rank=None
and writes the same dense resident ABI (`export_cdb3_x5v6_v1.py`).

## SCO-885 sensitivity and parent decision gate — ANALYTIC only

These reproduce the **proposed streamed champion**, not these diagnostic ROMs.
Their historical anchor is an aggregate; a defensible static/dynamic split for
that proposal is unavailable until the runtime exists.

| Proposed context | Retire legacy 8K table? | Estimated HWM | Margin to 8,357,228 B | Margin to physical 8,388,608 B |
|---|---|---:|---:|---:|
| 128 | yes, conditional | 7,153,128 | +1,204,100 | +1,235,480 |
| 128 | no | **9,266,664** | −909,436 | −878,056 |
| 256 | yes, conditional | 7,523,048 | +834,180 | +865,560 |
| 256 | no | **9,636,584** | −1,279,356 | −1,247,976 |

The task calls 8,357,228 B strict; SCO-303 calls it the owner stretch tier and
keeps 7,597,480 B as the historical strict tier. All thresholds are explicit.
There is no latency result here. Applying SCO-303 to these analytical numbers
alone: no-retirement cases exceed physical capacity, so recommend **SCO-885's
C256 first fallback**. Conditional retirement cases pass only the memory screen;
they do not establish either <=1,000 ms/token or deployment fit. A128 also does
not settle the owner's context-policy decision.

## Layout/checker disposition and exact prerequisite

No source-bound deployment-layout-v1 was emitted and no v2 checker PASS is
claimed. `emit_deployment_layout_v1.py` accepts an explicit synthetic allocation
config; it has no real-map import. Its optional synthetic build creates NOBITS
reservations and runs no decoder. Using that route would violate this task's
no-placeholder requirement. The real map contains static addresses, not the
failed heap's placements or measured lifetimes. The v2 checker exists in
`tools/t64calc`; its input is missing, not its implementation. Checker output:
**NOT RUN — no truthful source-bound layout contract available**.

Unblock by integrating a streamed row-packed 16K input loader and rank128 A/B
head into the pinned A2/x5v6 generator, oracle and resident ABI, then generating
a map-plus-runtime allocation/lifetime contract. Resolve the resulting linked
I-cache placement and require genuine ares DONE before scheduling the physical
step. Keep the existing ROMs as failed diagnostic evidence; do not upload them.

## Reproduction and later physical command

The executed command for each context was the following with CONTEXT set to
128 or 256 and OUTPUT_ROOT set to its new private build directory:

```sh
python3 scripts/build_heldout_x5_v6.py --output-root OUTPUT_ROOT --builds g5l2 \
  --moe-e 10 --moe-shared 704 --moe-expert 640 --moe-router-gemv \
  --a2-router-defer --engram real --vocab 16384 --ctx CONTEXT --emu
T64_ARES_RUN_ROOT=/Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/ares \
  bash benchmarks/n64/tools/run_ares_mac.sh ROM RUN_NAME 60 --wait-sram-done
GOARCH=arm64 GOARM64=v8.5 go run scripts/audit_g3_synth_champion_v1.go \
  -build BUILD_ROOT/g5l2 -context CONTEXT
```

The native compile commands use `-march=vr4300 -mtune=vr4300 -mabi=o64`;
ELFs are big-endian MIPS. The audit ran on the Mac Pro's Apple M2 Ultra at
ARM64 v8.5; `go vet` and both actual artifact/context checks passed.

The existing physical runner's exact interface, **prepared only, not run**, is:

```sh
python3 scripts/run_heldout_x5_v6_physical.py \
  --build /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/physical_ready_ctx256/g5l2 \
  --output /Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/physical_ctx256_r1 \
  --wait-lock 300 --session-limit 900
```

This is not presently ready to execute: the manifest/build at that path does
not exist, this runner does not implement benchmark-ROM readback, and the
builder hardcodes one guest repetition. After SCO-292 P1 and a qualified
non-EMU/fast-PI build, the physical lane must add verified ROM readback under
the same exclusive `sc64_session` and run r1/r2/r3 into distinct evidence paths.
Do not mistake an interface recipe for a qualified n=3 physical command.

Remaining acceptance items: two actual rank128 champion ROMs, source-bound
layouts with v2 PASS, successful high-water measurement, both ares DONEs, and
the readback-capable n=3 physical recipe. T-66 remains blocked on the runtime
and allocation-contract prerequisite above.
