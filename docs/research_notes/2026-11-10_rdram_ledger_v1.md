# G3 RDRAM ledger v1

Source: synthetic guarded ctx256 default pass 26, ELF `3b3771d5`, ROM `170d1f2a`,
`runtime_binding/t75_pass26_default_v1/g5l2` and `t75_pass26_default_run_v1`.
Physical run: 128/128 IDs and CRCs, 255 guards; not trained weights. The tool
`benchmarks/n64/g3_champ16k_runtime_v1/rdram_ledger.py BUILD --physical-run RUN
--tool-prefix /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf-`
checks capture/ELF identity and map coverage, emitting address-exclusive ranges.
The rebuilt default's `.intvectors`, `.text`, `.rodata`, `.data` match the
capture; debug paths change its ELF hash. Ledger uses the actual captured ELF.

| Partition | Bytes | Evidence |
|---|---:|---|
| exception vectors | 392 | allocated ELF/map |
| text | 241,104 | map contributions, includes 22,528 pad |
| rodata | 27,424 | map contributions |
| data | 17,720 | map, includes RSP images |
| small data / bss | 440 / 832 | ELF/map |
| bss | 1,129,928 | ELF/map |
| eh_frame / ABI / ctors | 4 / 24 / 24 | ELF/map |
| inter-section reserved/alignment | 676 | ELF section boundaries |
| heap, including sampled used and free | 6,904,440 | guarded libdragon ABI |
| heap boundary guard | 64 | runtime_guard.h |
| stack reserve | 65,536 | guarded libdragon ABI |
| UNACCOUNTED | 0 | parsed map coverage |
| **Total** | **8,388,608** | non-overlapping partition |

Sampled heap used 6,101,392; sampled aggregate heap free 803,048, not a
contiguous address range and not a worst-case guarantee. RDRAM sample is
7,585,560; the strict workload threshold 7,597,480 leaves 11,920, not 803,048.
The `HEAP` row is the address range; the separate arena descriptors are subsets,
not extra bytes. Three ring slots total 4,136,064; resident x5 67,648; resident
head 1,089,792; router 208,896; Engram projection 264,192; see JSON for others.
Static `.bss.state` (868,320) includes KV and activations; `.bss.model` is
151,196. Input row is 320; sector buffers are 4,096 each. RSP image objects
occupy 13,536 including object padding/metadata. Exact tokenizer/vocab text
tables are not linked in this ID-input synthetic runtime; visitor tokenizer is
a different build, so its cost and footprint cannot be inferred here.

Stack: measured paint not yet run. This exact build has no `.su` files;
`audit_rdram_peak.py` finds 343 unresolved direct targets and 39 indirect
callers. Its partial direct-path estimate is **not** a valid STATIC-BOUND.
The opt-in resource-sample build now paints below its current stack frame and
prints a later write high-water; startup, untouched frames and prior peaks are
not measured. A later physical run must bind it to that diagnostic ROM.

## Relocation candidates (hypotheses, not additive promises)

Ranking by theoretical weight-stream saving for bytes removed, at 19.46 MB/s.
Assumes an equal-sized portion of a shared streamed prefix is made resident and
read once/token; alignment, PI setup, concurrent transfers and changed code
layout are excluded. Actual gain may be zero or negative. Flash throughput is
not measured; do not apply the SDRAM rate to flash as a measured result.

| Candidate | Bytes | Touch/token; fetch cost | Maximum net ms/token | Risk |
|---|---:|---|---:|---|
| head factors to cart | 1,089,792 | full head once/decode; 56.002 ms | 0 if fetched once | PI serialization; exact if identical |
| Engram projection to cart | 264,192 | each token; at least 13.576 ms if full fetch | at most 0 | scheduling/DMA and exact quantization |
| router to cart | 208,896 | per token, partial access not measured; full fetch 10.735 ms | up to 10.735 less fetch | routing exactness and serialization |
| telemetry log buffer, remove | 32,768 | writes during capture; no fetch | 1.684 | removes diagnostic/crash visibility |
| printf object contributions, remove if dead | 29,280 | formatting frequency unmeasured; no fetch | 1.505 | shared by runtime/libdragon; not all removable |
| text pad, remove | 22,528 | alignment only; no fetch | 1.158 | changing pad breaks validated I-cache placement |
| pooled failure strings, remove if dead | 20,078 | error/report paths; no fetch | 1.032 | string pooling and required errors complicate removal |
| x5 resident to cart | 67,648 | actual subrange/frequency unknown | unknown | model metadata/weight access, extra DMA |

These candidates require dependency and physical exactness validation; ranks do
not establish removability. The non-debug production need of map contributions
is `unknown` until such a build is defined. No framebuffer allocation is
established by this ledger. Fixed-layout `codesign/include/rdram_memory_map.h`
is a different configuration and is not evidence for this linked image.

2026-11-11 guarded synthetic 128-token physical comparisons, baseline/scratch ABBA (split between scratch runs):
- Default `3ceabcfb`: ring 4,136,064 B; `sd_buf`/`sd_buf2` 4,096/4,096 B; sampled RDRAM 7,581,464 B; 777.544/777.548 ms/token.
- Verification scratch `d1946c0b`: `sd_buf2` 512 B; sampled RDRAM 7,577,880 B (3,584 B lower); 777.545/777.541 ms/token; mean 0.003 ms/token faster than the fresh baseline mean.
- Split ring `d3e3065e`: 3 x 883,328 + 2 x 495,360 = 3,640,704 B; sampled RDRAM 7,086,184 B (495,280 B lower); 894.050 ms/token; rejected.
- Each run: 128/128 IDs/full-logit CRCs, 255/255 guards, bank SHA/extents verified; fresh baseline mean is 0.454 ms/token above the historical 777.092. Split timing is 116.506 ms/token slower than the interleaved default; its I-cache conflict change is not isolated from the layout change.
- Two-slot control `1a9a0271`: sampled RDRAM 6,203,240 B (1,374,640 B below the scratch three-slot run); 1109.288 ms/token; 128/128 IDs/full-logit CRCs, 255/255 guards; 5100 transfers; rejected. Region scheduling is also disabled.
