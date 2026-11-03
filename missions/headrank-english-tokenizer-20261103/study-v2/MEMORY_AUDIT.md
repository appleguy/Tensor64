# Output-head memory, residency and tying audit — SCO-513, study v2

**Disposition:** keep **V=16,384 / rank 128 / untied factors / separate cartridge input embedding** as the provisional model choice. Rank 192 is the first quality challenger. Neither the previous synthetic dense Tick memory estimate nor the historical champion additive table is a complete champion deployment footprint. Actual champion fit remains **OPEN**, including alternatives that pass stretch arithmetic. No physical-console operation, GPU operation, runtime source edit, service change or issue mutation was performed for this audit.

**Source checkpoint:** Tensor64 main `40dbdaf495765412e05da9b1d453c7b9b0a71036`; exact inspected source SHA-256 values are in `memory/contract.json`. The working checkout is shared; source hashes, rather than a claim of a globally clean tree, identify the inputs. The original architecture decision and handoff remain unchanged. Evidence classes below use **PHYS** for earlier identified console measurements, **HOST** for this source/test work, **SIM** for Tick, and **ANALYTIC** for derived byte/work arithmetic.

## 1. Findings that change the interpretation

1. **The actual owner budget is 8,357,228 B.** The 7,597,480 B SOL5 high-water is a historical strict criterion, not the Expansion Pak boundary. Physical capacity is 8,388,608 B, leaving only **31,380 B between stretch and physical**. A candidate needs a complete live-set and measured peak; passing a subtotal is insufficient. The current SCO-303 description explicitly uses stretch and requests the exact champion-shaped ROM. Its older workspace `audit.py` and report still test strict; they are preserved as historical artifacts, not followed as current policy.
2. **Rank 96 has two different implementation costs.** The legacy MAC/byte formula is not an executable all-RSP rank 96 shape. The ordinary e2e backend requires columns divisible by 64. A padded rank 96 B matrix performs 128-column work and uses almost rank 128 storage. The x5v6 backend has a compact 32-column **CPU tail**, with different storage and unmeasured vocabulary-head CPU cost. These paths must not share one latency number.
3. **Vocabulary growth changes output state, not just weights.** Current `e_state` separately allocates float32 logits and int32 Q6 results. The RSP raw buffer is another fixed 65,536 B allocation plus 128 B guards. Retargeting 8K to 16K adds **65,536 B in the two state arrays** even if that raw buffer is retained. Retargeting 8K to 32K adds **262,144 B** across those arrays and an enlarged full-output raw buffer. The original vocabulary estimator changes only the head weights.
4. **The historical champion matrix has unreconciled substitutions.** Its 7,924,104 B anchor is P1/P1G, with synthetic routes and no real FP32 router. P3p with the deferred real router measured 8,152,736 B. The anchor also includes the legacy resident 8K dense tied embedding/head; the additive matrix does not document removing that 2,113,536 B table while adding the replacement factor head. These omissions can pull in opposite directions. They prevent using that matrix to certify fit or to reject resident rank 128/rank 192.
5. **True tied factors require an input execution contract.** Torch ties the same quantized A and B tensors. A transposed 8x64 quantization tile becomes 64x8; ordinary retiling/requantization is generally not exact tying. Input projection, selected B-row access, scale interpretation and activation rounding are additional costs and correctness requirements. There is no demonstrated deployed tied-input path in the inspected N64 runtime.

## 2. Exact head payloads and execution shapes

Let A have shape r×512 and B have shape V×r. Current packed weights use one 2-byte scale per 8×64 tile, plus two INT4 values per code byte. Runtime source reads the scale word as big-endian Q15; a training-side FP16 scale comment does not by itself specify the deployed numerical conversion.

For complete tiles:

`bytes(rows,cols) = rows*cols/2 + (rows/8)*(cols/64)*2`.

For a compact 32-column tail, the scale count rounds the column groups up:

`bytes_compact = rows*cols/2 + (rows/8)*ceil(cols/64)*2`.

For all-RSP padding, both code storage and executed columns round up to 64. All requested A row counts are divisible by 32, so A 96×512 requires no row padding. For the full A/B matrices in this study, code and scale lengths are multiples of 64 and introduce no extra internal section padding when the starts are 64-byte aligned. Headers, asset placement and allocator overhead remain separate.

| V16K head | A payload B | B payload B, full RSP tiles | Total B | RSP MACs, padded path |
|---|---:|---:|---:|---:|
| Rank 64 | 16,512 | 528,384 | 544,896 | 1,081,344 |
| Rank 96, B padded 128 | 24,768 | 1,056,768 | 1,081,536 | 2,146,304 |
| Rank 128 | 33,024 | 1,056,768 | 1,089,792 | 2,162,688 |
| Rank 192 | 49,536 | 1,585,152 | 1,634,688 | 3,244,032 |
| Rank 256 | 66,048 | 2,113,536 | 2,179,584 | 4,325,376 |
| Full dense 512 | — | 4,227,072 | 4,227,072 | 8,388,608 |

Rank 96's three byte figures are materially different:

- Historical ideal formula: **817,344 B**.
- Compact B96 plus complete scale groups: **819,392 B**. x5v6 runs 1,097,728 MACs on RSP plus **524,288 CPU tail MACs** at V16K, with per-row scale/floor/accumulate, cache and loop costs. The tail is not covered by the rank 128 head timing probe.
- Padded B128: **1,081,536 B**, only **8,256 B less than rank 128**. Padding preserves logical rank 96 if the additional activations/weights are zero. The deployed code representation encodes zero as nibble 8, i.e. byte **0x88**, not zero bytes. The model loader currently hardcodes rank 128, so a generalized export/parser is still required.

The compact tail source is `x5v6_main.c:rsp_gemv`; the original e2e `main.c:rsp_gemv` rejects it. No physical rank 96 or rank 192 head result is established by these source paths.

### Input table is a separate ABI expense

| Vocabulary | Existing tiled dense 512 input payload B | Proposed 272 B row table B |
|---|---:|---:|
| 8K | 2,113,536 | 2,228,224 |
| 12K | 3,170,304 | 3,342,336 |
| 16K | 4,227,072 | 4,456,448 |
| 24K | 6,340,608 | 6,684,672 |
| 32K | 8,454,144 | 8,912,896 |

The extra **229,376 B at 16K** comes from different scale sharing and row packing. A 272 B row has 256 B codes plus eight 2-byte scales. The tiled table shares each scale across eight rows, and its selected row codes are interleaved inside each 8×64 tile. It is not a contiguous 258 B row DMA. Either preserve that tiled format with gather/full-tile reads or version the row-packed exporter. One row stage is transient; the full dense input table need not consume RDRAM. Treat 272 B as a nominal payload, with exact DMA/cache alignment and headers still to specify.

## 3. Resident versus streamed heads

The deployed source keeps the dense embedding/head resident. The SCO-303 workspace has an **experimental HOST-only** rank 128 B-window asset and callback tests using 128-row windows; it is not an integrated physical head stream. Its format is a 64-byte header followed by 128 windows of 8,256 B at V16K/r128. A is sent through GEMV separately.

A useful first streaming contract is to retain A and stream B. The alternative that streams A+B must charge A's per-token traffic and staging separately. The following reservations assume 128-row windows, separate 64-byte aligned code/scale storage, and no alias with existing core/expert buffers:

| Factor head | A resident B | One aligned B window B | A + one window B | A + two windows B |
|---|---:|---:|---:|---:|
| Rank 64 | 16,512 | 4,160 | 20,672 | 24,832 |
| Rank 96 padded | 24,768 | 8,256 | 33,024 | 41,280 |
| Rank 128 | 33,024 | 8,256 | 41,280 | 49,536 |
| Rank 192 | 49,536 | 12,416 | 61,952 | 74,368 |
| Rank 256 | 66,048 | 16,512 | 82,560 | 99,072 |

These exclude output state, raw dot output/guards, DMA descriptors, general state and allocator overhead. A buffer may be rounded up while only its useful payload is transferred. If the serialized stride also rounds up, charge that padding to cartridge and PI separately. A full-width dense 128-row window has 33,024 B payload; it is another option, not a resident dense fit claim.

The older 8-cell champion model subtracts the entire rank head for streaming without providing an actual chunk reservation. That is incomplete. On the other hand, retaining a whole expert bank solely as a head staging buffer after expert work ends may waste memory; reuse is plausible only once the actual layer-prefetch, DMA, RSP, reader and verification lifetimes prove it.

### PI service is a distinct cost

The 2026-10-22 PHYS PI sweep used 64 KiB cart-to-RDRAM reads. At 46.875 MHz, control 207,422 ticks gives **14.8103866 MB/s** and fast 157,872 ticks gives **19.4588021 MB/s**. Fast used DOM1=(5,4,15,0); 4×32 MiB passed byte checks across two sessions. These are measured probe rates, not qualified 8 KiB head-window rates or PI-write rates.

Using these rates only as ANALYTIC service arithmetic:

| V16K B stream | Payload/token B | At control 64 KiB rate ms | At fast 64 KiB rate ms |
|---|---:|---:|---:|
| Rank 128 | 1,056,768 | 71.353 | 54.308 |
| Rank 192 | 1,585,152 | 107.030 | 81.462 |
| Rank 256 | 2,113,536 | 142.706 | 108.616 |

Rank 192 adds **528,384 B/token of B traffic**, or 27.154 ms under the fast-rate arithmetic, before the different chunk-count/overlap behavior is measured. With A also streamed, rank 128/192 add 33,024/49,536 B respectively. These are service estimates, not whole-token wall deltas: double buffering may overlap compute, but PI, SP DMA, CPU and shared RDRAM contention and request overhead decide the observed result. The sweep's approximately 0.22–0.23 ms residual per 64 KiB transfer is not a validated constant to apply to every 8 KiB window.

The older 11.7 MB/s pipeline and 13.99 MB/s peak constants in `t64cs_hybrid.py`, and the trained-G3 PWD5 median 14.762669 MB/s, refer to different measurements. They are not the endpoints of one statistical confidence interval. Tick's fast-PI transformation uses the 64 KiB fast/control duration ratio, not a claim that every stream obtains a universal bandwidth.

## 4. RDRAM allocation and lifetime ledger

The strict source-derived output allocation is:

`4V logits + 4V Q6 + max(65,536,4V) raw + 128 guards + 8r factor intermediates`.

For a dense path, retain the existing 128 intermediates unless a new runtime removes them; do not substitute 512 into this term. If rank 96 is padded only in B, the reusable quantization workspace must explicitly zero-fill the padded activation columns without reading beyond a 96-element mid-vector.

| Allocation | Existing source / proposed size | Allocation lifetime and remaining proof |
|---|---|---|
| ELF text/rodata/data/BSS, runtime, RSP queues | Exact champion map **unknown** | Code and static arrays persist. Must bind to real build and actual target ABI. |
| Resident embedding/head in A2 anchor | 2,113,536 B 8K dense payload | `read_resident_x5` maps this from `x5_resident.bin`; remains until case teardown. Replacement/removal must be explicit. |
| New resident A+B | Table above | Model lifetime if resident. Backing copy still required on cartridge or SD. |
| Core stream capacity | 2,625,408 B candidate source inventory | Group-retention plus prefetch can overlap; cannot casually alias a live next-layer slot. |
| Expert staging | 990,720 B double /495,360 B single | Fetch through final consumption, including outstanding DMA. Single bank may change stalls. |
| Committed KV | 348,160 B at 128 /696,320 B at 256 | Ten layers×272 B per position, including per-token scales. Persistent, not another addition to an anchor that already contains it. |
| Separate input row stage | 272 B nominal proposal | Lookup through decoded embedding availability; row format/alignment not settled. |
| Head q6 + logits | 8V B | Both allocated. Raw-to-q6 unpack and q6-to-logits/CRC phases overlap logically. |
| RSP raw result + guards | max(65,536,4V)+128 B | Existing allocation persists for the run. Above 16K requires larger output or chunking. |
| Mid-vector arrays | 8r B, current fixed 128 | New rank representation/export/parser must agree. |
| Engram projection/data/work | 189,440 B **allowance**, not exact inventory | Current real path includes fused 1024×512 projection, norms, sector buffers, retained evidence and scratch; compare actual build. |
| Selected Engram source arrays | At least 50,608 B | Existing arrays retain four token records until post-run verification; no automatic two-buffer reclamation. |
| Transaction staging/undo | Example 5,440 B per staged step for 10-layer scaled K/V only | At 8 steps,43,520 B payload; full inventory, metadata, ownership and atomicity remain unpriced. Do not charge copied undo if the real design uses proven references, or omit still-live overwritten state. |
| Display | Target allocation **unknown** | Existing benchmark video and the future renderer must be reconciled; resolution, pixel depth, number of buffers and queues count. |
| Tokenizer encoder/decoder and text | Target allocation **unknown** | Output token-string data can live in cartridge but indexes, current text and optional encoder structures must be priced. |
| Alignment, heap fragmentation, stack high-water, instrumentation | **Unknown** for champion | A source subtotal cannot replace linked extent plus measured allocation/stack evidence. |

The 50,608 B Engram subset is pinned in the existing SCO-303 `TARGET_LIFETIMES.md`: 8,192 B sector buffers; 8,192 B vector/prefill temporaries; 16,384 B four projection records; 16,384 B four before/after state pairs; 1,456 B row/address/timing records. It excludes additional quantizers, CPU oracles, state, trace, metadata and stack. It is neither a net increment nor the full Engram footprint.

A safe lifetime proof must account for both **logical use** and **reserved storage**. Static arrays remain allocated after their logical use ends. Peak is the union of genuinely concurrent physical ranges, not a sum of every historical subtotal, and not the minimum obtained by overlaying buffers whose producer/consumer completion is unproven.

### Historical champion screen, recomputed against all tiers

The original formula is retained verbatim:

`7,924,104 +189,440 +272 +(ctx256?348,160:0) +(resident?1,089,792:0) -(single?495,360:0)`.

| Context | Head | Expert banks | Historical estimate B | Margin to strict B | Margin to stretch B | Margin to physical B |
|---:|---|---|---:|---:|---:|---:|
| 128 | Resident | Double | 9,203,608 | −1,606,128 | −846,380 | −815,000 |
| 128 | Resident | Single | 8,708,248 | −1,110,768 | −351,020 | −319,640 |
| 128 | Streamed | Double | 8,113,816 | −516,336 | +243,412 | +274,792 |
| 128 | Streamed | Single | 7,618,456 | −20,976 | +738,772 | +770,152 |
| 256 | Resident | Double | 9,551,768 | −1,954,288 | −1,194,540 | −1,163,160 |
| 256 | Resident | Single | 9,056,408 | −1,458,928 | −699,180 | −667,800 |
| 256 | Streamed | Double | 8,461,976 | −864,496 | −104,748 | −73,368 |
| 256 | Streamed | Single | 7,966,616 | −369,136 | +390,612 | +421,992 |

**Three cells fall under stretch arithmetically; zero cells are fit-qualified.** This is not a new completed model. Source review found two opposing unresolved effects: P3p's actual router/layout costs 228,632 B more than P1; retiring the legacy resident 8K dense table could reclaim 2,113,536 B if the replacement is correctly integrated. Both must be reconciled with real allocations. Therefore the above-band cells are failures of the historical formula, not proofs that the architecture is physically impossible.

The existing SCO-303 synthetic linker prototype reserves 4,901,520 B and explicitly sets `deployment_fit=false`. Its four-byte nop plus NOBITS/NOLOAD placeholders are not a real decoder, real image offsets or measured high-water. The actual training run manifest was rejected as an unsupported deployment-layout schema. These artifacts provide useful layout-test infrastructure; they do not close the champion peak.

## 5. Cartridge and SD accounting

SC64 has a fixed 64 MiB cartridge SDRAM address space. The active study uses a 128 KiB save reservation, so ROM address extent must stay at or below **66,977,792 B**. With USB logging enabled, guest-read weights must avoid the 1 MiB reserve at ROM offsets **0x03800000–0x03900000**. Payload capacity after both reserves is at most **65,929,216 B**, before alignment holes and headers. This payload number is distinct from image address extent. The source's larger nominal USB area does not imply every byte is overwritten; the study conservatively preserves the current 1 MiB runtime policy.

A physical A2 image once returned wrong expert bytes where an expert pool crossed the USB logging address; a gapped layout passed 3/3. Read-range placement matters, not merely total file length. 64DD must be disabled on that measured setup because its IPL mapping covers another region.

The champion's conditional cartridge estimates disagree: 64,246,272 B in one weight accounting,66,759,360 B in a footprint+prefix cross-check before omitted Engram projections, and 67,948,672/69,038,464 B in alternate builder-based substitutions. None is a verified final ROM image. Resident versus streamed output does **not** remove its backing copy. An untied 16K input table consumes 4.23–4.46 MB depending on ABI; truly tied factors can save that storage, but only after the shared quantized numerical/input contract is implemented.

Engram's prime-rounded row scenario occupies **433,698,816 B** in sector-bounded packed15 form including a 4 MiB prefix. That fits the 512 MiB SD capacity arithmetically. A nearby dense ROWS12 scenario uses unrounded row counts and 433,692,672 B; these 6,144 B-different figures refer to different row geometries and are not interchangeable. Eight random sectors is 4,096 B of **SD** traffic per token, with additional PI/CPU handling as dictated by the path. SD size must never be charged as resident RDRAM.

The PHYS short 64 KiB SD-to-BRAM overlap result does not transfer automatically to long layer DMAs: the existing CDB3 long-transfer experiment recorded a large slowdown. No new head-stream model credits that overlap without a matching schedule test.

## 6. Genuine tying: what must be implemented and tested

The mathematical tied form is `E[token] = B[token,:] A`, `logits = B(Ah)`. Its logical stored parameter payload is A+B, not A+B plus another learned embedding. It adds **512r input-projection MACs/token**: 65,536 at rank 128, 98,304 at rank 192. This work may be modest beside the output head, but its actual N64 path is unknown.

Three implementation issues matter:

- **Selected-row access.** B is output-tiled, so its input row is interleaved. A resident B permits a CPU gather; a streamed B needs a defined cartridge read/gather format. A duplicate row-packed B layout costs storage even if it represents the same learned tensor.
- **Transpose scales.** One 8×64 tile of A-transpose draws from eight distinct original 8×64 scale tiles. Requantizing transposed floating weights changes their quantized values. A custom transposed kernel preserving original scales, a finer-scale representation, or a new symmetric/coarser QAT scale layout can solve this, with different storage/speed/quality costs. Merely charging one ordinary transposed copy's bytes does not solve numerical equivalence.
- **Activation and reduction contract.** Current Torch tied input multiplies the dequantized B row by dequantized A. A native INT16 activation path introduces a requantizer and per-tile fixed-point rounding. Its scale, saturation, accumulation and tie behavior must be modeled during training/export and compared on target. Same real-valued matrix formula alone is insufficient.

For a duplicated conventional transpose, nominal payload would be 33,024 B at rank 128 or 49,536 B at rank 192 (padded rank 96 also needs 33,024 B). This is only a storage scenario: a conventional independently quantized transpose generally breaks exact tying. Do not recommend tied input solely from a claimed free 4.46 MB saving.

## 7. Qualification gates and recommendation

**Qualify rank 128 versus 192 first**, on the same 16K tokenizer, body, source-disjoint raw-byte corpus, initialization protocol, training budget and exported numerical contract. Head payload grows 544,896 B; this is a meaningful capacity trade. Keep separate equal-original-byte and equal-compute views where the extra head work changes cost. Report trained bits per original byte, named-entity/numeric tail behavior, factual/answer quality, repetition and native stopping transitions; tokenizer compression or tensor count alone cannot answer quality.

For the N64 acceptance build:

1. Emit a real deployment-layout manifest from the built ELF and asset image, with no placeholders. Identify legacy assets replaced, retained router precision, all code/data/BSS and output buffers, complete KV/scales, Engram state, display/tokenizer, stack and heap.
2. Build the 128 and 192 heads first; compare source/host packed intermediate results with a fixed original-byte test panel. Specify signed floor, saturation, exact control IDs and output decoding. If streaming is selected, test window boundaries, both buffers, cache visibility, missed/late DMA and no stale result reuse.
3. Freeze a workload-specific schedule/timing prediction before physical capture. Use the established SCO-303 physical owner and canonical SC64 lock; record ROM/source/hash, context, PI tuple, head location, chunk policy and instrumentation.
4. Measure complete token wall, generated English bytes/s, and actual high-water at context 128 and 256. Judge high-water against **8,357,228 B stretch** and physical bounds, with a complete ledger and no correctness failure. Do not reuse the measured 671,824 B dense estimator miss as a universal correction.
5. Adopt an alternative only after quality/English-byte throughput is worthwhile under actual memory. Rank 96 needs either its compact CPU tail measured or its padded cost accepted; rank 256 follows only if the quality/frontier warrants it. Dense remains a quality control and residency/streaming option subject to its own layout.

No new rank, vocabulary or input coverage ABI is frozen by this audit. The missing exact champion layout is a concrete integration gate owned by existing SCO-303, not a reason to re-open owner permission for this authorized CPU study.

## 8. Reproduction, receipts and retention

Run from the repository:

```sh
python3 -B missions/headrank-english-tokenizer-20261103/study-v2/memory/audit_memory.py
```

The script uses only the standard library, verifies the inspected source hashes, and emits 30 head-payload rows across 8K/12K/16K/24K/32K and 64/96/128/192/256/dense. **10/10 HOST tests passed**: source pins,16K anchors, all three rank 96 representations, compact tile address extent, encoded-zero rule, V-buffer growth/dense intermediates, streamed-window/header scope, transpose-scale incompatibility, grid alignment and strict/stretch distinction. These tests prove the arithmetic/source contract, not N64 runtime correctness or model quality.

Files: `memory/contract.json`, `memory/audit_memory.py`, `memory/matrix_payloads.csv`, `memory/validation.json`, this report and the source ledger. No original source or result was overwritten. Rollback is removal of these new study-v2 audit paths or a scoped inverse commit; do not revert other agents' work. Retain until an accepted real deployment manifest plus trained/physical qualification supersedes this study.

### Primary local evidence locators

- `codesign/event_sim/capacity.py`: budgets, dense geometry, runtime estimate, immutable-freeze checks.
- `codesign/event_sim/vocab_whatif.py`: head-only memory substitution, physical ratio inputs, requantization assumption.
- `benchmarks/n64/e2e_decoder_v1/{e2e_core.h,e2e_core.c,main.c}`: arrays, fixed-rank parser, GEMV backend and output handling.
- `benchmarks/n64/heldout_x5_v6/{x5v6_main.c,x5v6_common.h}`: compact CPU tail, resident legacy head, output guards, allocation/high-water source.
- `benchmarks/n64/kernels/gemv_i4.c`: tile addressing, zero representation, scale and signed-floor contract.
- `scripts/{x5v6_moe.py,build_heldout_x5_v6.py}`: packed bytes, USB/save windows, estimator omissions and build manifest.
- `experiments/t64_quality/{model.py,t64cs_hybrid.py}`: QAT tile geometry, tied quantized tensors and footprint assumptions.
- `docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md`: identified P1/P3p high-water, router and cart-layout evidence.
- `docs/research_notes/2026-10-22_pi_timing_sweep_physical_results_v1.md` and `codesign/event_sim/freeze_pifast.py`: measured 64 KiB rate/tick domain.
- Existing SCO-303 workspace: `REPORT.md`, `layout_prototype/receipt.json`, `manifest_adapter/champion_run_manifest_rejection.json`, `build_integration/joint_replay/TARGET_LIFETIMES.md`, `build_integration/attention_adapter/head_window_asset.py`.
- Historical matrix: `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/tick-multipos/RESULT.md`; preserved separately from this correction.
