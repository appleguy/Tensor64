# Pipe WP3a: VR4300 CPU `asoft` inventory

**Evidence labels:** stage time is **MEASURED-PHYS**; instruction counts and loop-trip products are **ANALYTIC** from the exact binary/source; latency and cycle calculations are **ANALYTIC** from the cited vendor manual; cache and unmeasured effects are **UNKNOWN**. Address ranges, source lines, and printed pages are artifact locators, not performance values.

## Scope and binary identity

This is the successful CPU softmax path inside the compiler-emitted `attention` function used by fv3_r1. It includes the TICK start clock read, stage begin/end hooks, per-head score and max scan, `e_expf` plus running sum, normalization, output probability scaling/quantization, the eight-head loop, and `sync_out`. The measured TICK bracket is entered through the `TICK` macro (`e2e_core.c:153`), which samples the clock inside its callback, so `0x8001d5ac` is the start of the compiled instrumentation code, not an exact hardware-timestamp instruction; the compiler placed the head-loop tail and stage-end blocks at `0x8001d37c..0x8001d444`, including the ending clock/tick update. Cold failure and empty-context blocks are excluded. `inventory.json` contains each in-scope basic block, exact range, instruction count and mix, successors, symbolic trips, dependencies, and its decoded instruction lines.

The exact fv3_r1 ELF and ROM were available; no substitute rebuild was needed:

| Item | Identity |
|---|---|
| Capture | `fv3_r1`, `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_pifast/captures/20261022T212932Z_fv3_r1/` |
| ELF | `x5v6_g5l2.elf`, SHA-256 `8f292f30fb516eb9de8b916a09cffdb60159645607fd356fb3dfe4f794b12b2f` |
| ROM | `x5v6_g5l2.z64`, SHA-256 `7bbe398a7add1fc35c4b02d46881226b5445a30b27447383d6d54a6b6b8c1b9e` |
| Recipe | `scripts/build_heldout_x5_v6.py` and `benchmarks/n64/heldout_x5_v6/Makefile`; capture `manifest.json` records the exact `make` command, staged source hashes, flags, and build inputs digest. |
| Build | Captured `manifest.json`: `source_ref=8e73370`, `build=g5l2`, `X5V6_F=1344`, `X5V6_G=5`, `X5V6_R=2`, `X5V6_ENGRAM_REAL=1`, `X5V6_PI_FAST=1`; flags include `-O2 -fno-fast-math -ffp-contract=off`. Staged `e2e_core.c` SHA-256 `115e42fe56eabe46504d84e4a7f33f351c25f74f7abeb6ee0fa681845fe9a842`. |
| Disassembler | `mips64-elf-objdump -d --disassemble=attention`, GNU Binutils 2.45, from the capture's recorded N64 toolchain prefix. |
| Disassembly artifact | [`fv3_r1_attention.objdump.txt`](fv3_r1_attention.objdump.txt), SHA-256 `276cf67962e604dc7144238ca8b2af502da8c802277ea181d3d5714c4c823790`. |

Build settings and source hashes come from the fv3_r1 capture `manifest.json`; the ELF and ROM hashes independently match the capture. The helper pin is `pin.json` in the same capture. The analyzed source is the staged, X5-patched e2e core; its softmax body is staged `e2e_core.c` lines 211 onward and matches `benchmarks/n64/e2e_decoder_v1/e2e_core.c` lines 240–270. `e_expf` (public lines 141–143) delegates to `t64_expf` in `benchmarks/n64/kernels/t64_kernels.h` lines 101–120; its exact staged header SHA-256 is `8a129a9dab0590f7b2bb7edf863b1e0aef75556dec441e78eb19d5f3d7dde565`. The ELF has inlined the function into `attention`.

## Source path, exact-FP contract, and trip derivation

In public `e2e_core.c`, `attention()` wraps score quantization in `S_AQUANT`, the key dot in `S_AKEY`, and the CPU operations in `TICK(s, S_ASOFT, ...)` (lines 187–270). The capture's staged source adds `e_stage_hook(stage, begin)` around each TICK body at staged lines 119–120; these callbacks are present in the disassembly. TICK's start/end clock reads and hook callbacks are inside the recorded stage bracket; their cost is UNKNOWN. The softmax body processes `h=0..E_NH-1`, uses `n=s->pos+1`, computes `sc[t] = exp(sc[t]-mxs)` in increasing `t`, accumulates `sum = sum + sc[t]` in that same order, then computes `(sc[t]/sum)*vs[t]`. It finds `maxw`, scales by `maxw/32767`, clamps scale to at least `1e-12`, and uses `lrintf` followed by integer clamps to emit `wcodes`.

`t64_expf` has explicit lower/upper clamps, `lrintf` range reduction, a fixed Horner polynomial and a final power-of-two scale. The capture build uses `-fno-fast-math -ffp-contract=off`; the binary shows distinct `mul.s` and `add.s` instructions, with no fused operation. Any proposed transformation must preserve the current operation order, binary32 rounding, `lrintf` rounding, clamp boundaries, and output integer clamps. This report proposes no code transformation.

Source constants are `E_NH=8` and `E_CTX=128` (`e2e_core.h:18`). The loop bound is `n=min(pos+1,E_CTX)`; the active position for the measured token is not exposed in the public capture manifest, so exact `n` for that token is **UNKNOWN**. The fv3_r1 manifest reports 5 groups, 2 logical layers per group, and 2 passes per group. From `e_step()`'s nested `g/r/l` loops (`e2e_core.c:274+`), this gives **ANALYTIC** `5×2×2=20` attention calls per decoded token, with **ANALYTIC** `20×8=160` per-head calls. At the full-context ceiling `n=128`, the scan, exp/sum, and normalization loops each have **ANALYTIC** `20×8×128=20,480` active-row iterations. The code-output loop always visits `E_CTX=128` entries per head, or **ANALYTIC** `20×8×128=20,480` entries; only `t<n` takes its divide/`lrintf` path. These are source/build-derived counts, not observed hardware instruction counts.

## Basic-block inventory

Each row's opcode mix is `load/store/int/FPU/branch`. FPU and CPU execution timing rules are in the latency section below; code paths calling `lrintf` or `memset` have a separate **UNKNOWN** call cost. Unlisted CPU instructions and stores have a one-PClock instruction base; `LWC1`/`LDC1` use the manual's one-cycle base plus one cycle only for an immediate dependent load-use (Table 7-13: 2/1). Cache-hit/miss service, writeback, and `sync_out` effects remain **UNKNOWN**. Conditional basic blocks have their symbolic enclosing-loop trip count; their actual taken counts are **UNKNOWN** without the captured softmax inputs.

| Start–end | Instructions | Mix L/S/I/F/B | Dynamic trip count | Dependency / latency |
|---|---:|---:|---|---|
| `0x8001d37c–0x8001d3b0` | 14 | 4/4/5/0/1 | Head completion, 8 heads/call | Head counter; branch/issue 1 PClock, §7.5.6 p. 232 |
| `0x8001d3b4–0x8001d3c8` | 6 | 2/0/3/0/1 | Once after 8 heads | `sync_out` and stage-end hook; callback cost UNKNOWN |
| `0x8001d3cc–0x8001d3dc` | 5 | 2/0/2/0/1 | Once after 8 heads | Stage-end callback and clock read; cost UNKNOWN |
| `0x8001d3e0–0x8001d3e8` | 3 | 1/0/1/0/1 | Once after 8 heads | `LW→BEQZ` immediate interlock (+1), §4.6.5 p. 109; callback cost UNKNOWN |
| `0x8001d3ec–0x8001d3f0` | 2 | 0/0/1/0/1 | Once after 8 heads | Stage-end accounting; callback cost UNKNOWN |
| `0x8001d3f4–0x8001d404` | 5 | 1/0/3/0/1 | Once after 8 heads | `LW→BEQZL` immediate interlock (+1), §4.6.5 p. 109; clock/cache cost UNKNOWN |
| `0x8001d408–0x8001d40c` | 2 | 0/0/1/0/1 | Once after 8 heads | Conditional clock call path; routine cost UNKNOWN |
| `0x8001d410–0x8001d438` | 11 | 3/1/6/0/1 | Once after 8 heads | Ending clock read and tick accumulation; routine/cache cost UNKNOWN |
| `0x8001d43c–0x8001d440` | 2 | 0/0/1/0/1 | Once after 8 heads | Conditional clock call path; routine cost UNKNOWN |
| `0x8001d444–0x8001d444` | 1 | 0/0/1/0/0 | Once after 8 heads | Move returned clock sample |
| `0x8001d5ac–0x8001d5b4` | 3 | 1/1/0/0/1 | Once per attention call | `LW→BEQZL` immediate interlock (+1), §4.6.5 p. 109; TICK start clock call cost UNKNOWN |
| `0x8001d5b8–0x8001d5bc` | 2 | 0/0/1/0/1 | Once per attention call | Conditional clock call path; cost UNKNOWN |
| `0x8001d5c0–0x8001d5c0` | 1 | 0/1/0/0/0 | Once per attention call | Store clock result |
| `0x8001d5c4–0x8001d5d0` | 4 | 2/0/1/0/1 | Once per attention call | `LW→BEQZL` immediate interlock (+1), §4.6.5 p. 109; hook cost UNKNOWN |
| `0x8001d5d4–0x8001d5dc` | 3 | 0/0/2/0/1 | Once per attention call | Begin-stage callback; cost UNKNOWN |
| `0x8001d5e0–0x8001d628` | 19 | 5/5/9/0/0 | Once per attention call | Stage setup and loop state |
| `0x8001d62c–0x8001d638` | 4 | 0/0/3/0/1 | Once per head | 512-byte scratch `memset`; call cost UNKNOWN |
| `0x8001d63c–0x8001d640` | 2 | 1/0/0/0/1 | Once per head | Active-length check; branch data path UNKNOWN |
| `0x8001d644–0x8001d694` | 21 | 7/0/13/1/0 | Once per head | Scan setup; LWC1 2/1 cycles, p. 230; cache service UNKNOWN |
| `0x8001d698–0x8001d6d0` | 15 | 2/1/5/6/1 | Per head × `n` | Dot → CVT.S.W → three dependent MUL.S → compare/max; p. 233; independent load separates LWC1 and use |
| `0x8001d6d4–0x8001d6d4` | 1 | 0/0/0/1/0 | Conditional scan path × `n` | Max update; C.cond.S 1 PClock, p. 233 |
| `0x8001d6d8–0x8001d6e0` | 3 | 0/0/1/1/1 | Per-head scan exit/backedge | Compare and loop branch; path count UNKNOWN |
| `0x8001d6e4–0x8001d6f4` | 5 | 3/0/1/1/0 | Once per head | Scan completion and exp-loop setup |
| `0x8001d6f8–0x8001d710` | 7 | 1/0/2/3/1 | Per head × `n` | Score−max, clamp compare and branch; branch choice UNKNOWN |
| `0x8001d714–0x8001d720` | 4 | 0/0/1/2/1 | Conditional exp path × `n` | Exp upper clamp; branch choice UNKNOWN |
| `0x8001d724–0x8001d724` | 1 | 0/0/0/1/0 | Conditional exp path × `n` | Clamp select move |
| `0x8001d728–0x8001d734` | 4 | 0/1/1/1/1 | Regular exp path × `n` | Range multiply and `lrintf`; call cost UNKNOWN |
| `0x8001d738–0x8001d7d4` | 40 | 7/0/13/20/0 | Regular exp path × `n` | Convert/range reduction and Horner MUL.S/ADD.S chain; pp. 231–233 |
| `0x8001d7d8–0x8001d7e0` | 3 | 0/1/0/1/1 | Per head × `n` | Store exp and dependent running ADD.S; p. 233 |
| `0x8001d7e4–0x8001d7ec` | 3 | 0/0/2/1/0 | Once per head | Normalization loop setup |
| `0x8001d7f0–0x8001d818` | 11 | 2/1/3/4/1 | Per head × `n` | LWC1 → independent LWC1 → DIV.S → MUL.S/max; LWC1 p. 230, FP p. 233; cache UNKNOWN |
| `0x8001d81c–0x8001d81c` | 1 | 0/0/0/1/0 | Conditional max update × `n` | Max move following compare |
| `0x8001d820–0x8001d824` | 2 | 0/0/0/1/1 | Per head × `n` | Normalization loop backedge |
| `0x8001d828–0x8001d840` | 7 | 2/0/2/2/1 | Once per head | maxw DIV.S and clamp comparison; p. 233 |
| `0x8001d844–0x8001d844` | 1 | 0/0/1/0/0 | Conditional scale clamp | Integer select |
| `0x8001d848–0x8001d848` | 1 | 0/0/1/0/0 | Conditional scale clamp | Clamp value |
| `0x8001d84c–0x8001d850` | 2 | 1/0/0/0/1 | Once per head | Store scale and quant-loop setup |
| `0x8001d854–0x8001d870` | 8 | 2/1/4/0/1 | Once per head | Output-code loop setup |
| `0x8001d874–0x8001d874` | 1 | 0/0/1/0/0 | Output loop setup | Initialize integer result |
| `0x8001d878–0x8001d888` | 5 | 0/1/3/0/1 | Per head × 128 entries | Zero padding path and loop end |
| `0x8001d88c–0x8001d894` | 3 | 0/0/2/0/1 | Per head × 128 entries | Valid `t<n` test; branch count UNKNOWN |
| `0x8001d898–0x8001d8a0` | 3 | 1/0/0/1/1 | Valid output entries only | LWC1 → JALR → delay-slot DIV.S → `lrintf`; load p. 230, call/cache cost UNKNOWN |
| `0x8001d8a4–0x8001d8b4` | 5 | 0/0/4/0/1 | Valid output entries only | Integer clamp and signed conversion |
| `0x8001d8b8–0x8001d8bc` | 2 | 0/0/1/0/1 | Per head × 128 entries | Output loop backedge |

The JSON provides exact instruction lines and CFG successors for all 44 blocks; its per-block dependency notes provide the register/data chain. Latency rules below apply to every listed opcode; unsourced call and cache effects remain UNKNOWN.

## Dependency and latency rules

Primary source: NEC, *VR4300, VR4305, VR4310 64-Bit Microprocessor User's Manual*, document U10504EJ7V0UMJ1, 7th edition (August 2000), source record `vr4300-manual` in the expanded corpus `SOURCES.json`. Its exact PDF SHA-256 is `b7c1900f1707a4b238ebd82af1669e9628e4df4875ceabfa012a9d95b4716b75`; the private searchable extraction is not reproduced here. See `/Volumes/NVM/n64-research/n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md` for provenance and rights limits.

- **ANALYTIC, §7.5.6 pp. 230–233, Tables 7-13/7-14:** ordinary single-precision `ADD.S`/`SUB.S` execution is 3 PClocks; `MUL.S` is 5; `DIV.S` is 29; `C.cond.S` is 1. If the next instruction needs that result, add one PClock for the hardware interlock. These are execution latencies, not an instruction-throughput benchmark. Page 231 describes data-dependent early completion for exceptional/trivial operands and says multiply and add do not overlap; absent the actual FP operands, early completion is **UNKNOWN** and is not credited in the scenario below.
- **ANALYTIC, §7.5.6 p. 232:** unlisted CPU/FPU instruction delays are one PClock; dependent FPU results require the additional interlock described above. Table 7-14 p. 233 lists `CVT.S.W` as 5 PClocks for W input. `BC1T`/`BC1F` are one PClock plus their architectural delay-slot instruction.
- **ANALYTIC, §7.5.6 p. 230, Table 7-13:** `LWC1` is shown as 2/1; the note says the hardware interlocks one cycle if a load result is consumed in the load delay slot. `SWC1` is one instruction cycle. The exact cache service time is not given by this table.
- **ANALYTIC, §4.6.5 p. 109:** integer `LW` has a one-PClock load delay when its result is needed by the immediately following instruction; `LW→BEQZL` in the TICK boundary blocks therefore adds one interlock cycle. Cache/miss service remains **UNKNOWN** (§§4.6.6–4.6.7 pp. 110–111).
- **UNKNOWN:** `lrintf` implementation cost / call and return interlocks; `memset` cost; cache state and miss service; CPU/RDRAM contention; `sync_out` cache maintenance; telemetry-hook cost; and any DMA/queue effect. No value is assigned to these.

## Three manual spot checks

1. **Score multiply dependency.** Disassembly: `8001d6a0: cvt.s.w $f0,$f0`; `8001d6a4: mul.s $f0,$f0,$f4`; `8001d6b4: mul.s $f0,$f0,$f2`. Manual §7.5.6 p. 233, Table 7-14: “Mul.fmt” has 5 PClocks; the dependent-result note adds one. **ANALYTIC:** the dependent pair requires `6+6` PClocks, excluding other instructions and data/cache delay. This matches the chain in the disassembly.
2. **Exponential Horner recurrence.** Disassembly: `8001d760: mul.s $f0,$f0,$f12`; `8001d768: add.s $f0,$f0,$f2`; `8001d770: mul.s $f0,$f0,$f12`. Manual §7.5.6 pp. 231–233 says “there can be no overlap between multiply and add”; Table 7-14 gives `Mul.S=5`, `Add.S=3`, plus one for a dependent result. **ANALYTIC:** the displayed `mul→add→mul` chain is `6+4+6` PClocks. No reassociation or fused multiply-add is assumed.
3. **Normalization load-use and divide chain.** Disassembly: `8001d7f0: lwc1 $f0,0(v0)`; `8001d7f4: lwc1 $f2,0(s1)`; `8001d7f8: div.s $f0,$f0,$f25`; `8001d7fc: addiu s1,s1,4`; `8001d804: mul.s $f0,$f0,$f2`. Manual §7.5.6 p. 230, Table 7-13 notes an interlock if the load result is used in the “load delay slot”; the second independent load is between the first load and its use. Table 7-14 p. 233 prints “Div.fmt 29” for single precision, plus one for a dependent consumer. **ANALYTIC:** the divide contributes 30 PClocks before the dependent multiply's 6. Cache and other stall time remain **UNKNOWN**.

The quoted assembly lines are from the committed capture-derived disassembly. Manual timings are concise paraphrases of the named table and notes, not a redistribution of the private manual text.
