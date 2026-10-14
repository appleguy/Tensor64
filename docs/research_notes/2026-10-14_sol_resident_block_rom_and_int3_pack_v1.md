# Resident recurrent block ROM and dense INT3 pack

## Summary

Built a standalone, create-only resident recurrent block ROM and an assembled dense-INT3 unpack prototype. No console/SC64 operation, GPU work, model inference or WRX80 queue change was performed.

The ROM uses one physical d512 layer four times, INT4 8x64 tiles with FP16 scales, eight Q/two KV heads, FFN1024, full 128-token INT8 KV histories, and a 512→128→8192 factorized head. It times all projections, activation quantization, scale application, RMSNorm, RoPE, CPU attention/softmax, SwiGLU and residuals. Every recurrent pass owns a separate KV history and executes K/V projections; this is an explicitly independent-KV control, not the queued shared-loop-KV model.

A signed-code CPU reference compares all 512 block outputs and 8192 head logits bit-exactly against the unsigned-dot RSP path. Host contract checks passed, as did 21 Python contract tests. Physical RSP correctness, elapsed ticks and high-water remain unmeasured. The strict sibling verifier rejects incomplete SRAM, CRC/ROM mismatches, failed vectors, DMA guard damage and inconsistent/overlapping timing.

**ANALYTIC:** dense INT3 uses 192 code bytes plus two FP16-scale bytes per tile, versus 258 bytes for nibble-aligned INT3: 24.81% fewer total bytes. Its conservative prototype costs much more unpack work: an idealized decode-plus-MAC ceiling of 40.0–41.2 MMAC/s, before scaling, combines and DMA. This is not a deployed INT3 GEMV result.

ROM SHA-256: `8f99aeff836624c3a080c171fa98cb9d667702f7b82a74ae09bcc287556dce4c`. The artifact and one-command owner run recipe are below. Physical execution still awaits owner authorization.

## Artifact and build evidence

Artifact directory:
`/Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol2_resident_block_v1_build4/`

| Item | Source/build evidence |
|---|---|
| ROM | `resident_block_v1.z64`, 229,376 bytes; SHA above |
| ELF | `resident_block_v1.elf`; SHA `c90d9fb7c3b1d572a4f71edc500caf3ffe3b1ea200db626cbec425967e950cac` |
| Build identity | `t64rom1:rb1766b8e2e2458cd81790a`; derived from source fingerprint |
| Manifest | `manifest.json`: source hashes, parent Git revision, compiler, libdragon/n64.mk hashes, numeric contract, no-physical-run flags |
| Native toolchain | GCC 16.2.0; inherited libdragon fast-math explicitly removed; ordered FP32, contraction disabled |
| RSP resources | INT4 overlay text/data 3192/3168 bytes; standalone INT3 prototype 480/1424 bytes; each fits its separate IMEM/DMEM domains |

Build again into a **new** destination:

```sh
python3 scripts/build_resident_block_v1.py --output /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol2_resident_block_v1_rebuild
```

The builder refuses an existing destination, stages only hash-pinned sources into a temporary path without spaces, invokes native libdragon make, patches the established SRAM ROM header, detects concurrent input edits, and retains ROM/ELF/build objects. It has no hardware or GPU code path. Synthetic weights are generated in RDRAM before timing, rather than streamed from cartridge.

## Measurement and numerical contract

New sources are isolated under `benchmarks/n64/resident_block_v1/`; production RSP and telemetry sources are included/reused without edits. The unrelated trained-G3 verifier was left untouched.

**ANALYTIC:** the block executes 28 linear calls / 8,912,896 MACs; the head executes two calls / 1,114,112 MACs. CPU attention adds 524,288 MACs across the recurrent passes. All buffers are preallocated. One warmup precedes state reset, scalar-reference execution, timed block and separately timed head.

Activations use dynamic INT16 codes bounded by ±8191. The production RSP computes unsigned INT4 dot sums; CPU subtracts `8*sum(activation)`, applies the original positive FP16 scale per tile in column-group order, then the activation scale. The independent scalar dot multiplies signed codes directly. No tolerance or reduced output sample replaces bit comparison. RMSNorm gamma is synthetic one; RoPE position is fixed at 127; the KV window is fully populated before execution and its last slot is updated per pass.

SRAM reuses the trained-G3 `T64HW02\0` envelope: 32-byte BE header, CRC over exact text payload, DONE only after successful completion, reserved trailer version two, embedded ROM ID and SHA-bound build manifest. Sixty block and three head stage records retain raw start/end/delta; linear subtimers separate quantization, cache maintenance, RSP and scale epilogues. Heap sampling occurs after every stage and outside its subinterval; whole-block time includes this small sampling overhead. High-water is conservative accounting: reserved nonheap RDRAM plus peak allocated heap, including the CPU reference. It does not measure dynamic stack use.

The sibling verifier additionally checks the exact geometry, stage order/enclosure, all-vector comparisons, guards, heap equations, nominal-clock agreement and optional ELF hash. It preserves raw CP0 counts and requires external capture provenance/calibration before a physical rate claim.

## Owner run recipe — proposed, never executed here

After physical approval, the existing exclusive SC64 operator can initiate **one** run with the existing supervisor:

```sh
python3 scripts/sc64_live.py upload --reboot --timeout 20 /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol2_resident_block_v1_build4/resident_block_v1.z64
```

This uses the existing hot-reload path and SC64 ownership lock. It assumes the currently running ROM supports that path; otherwise the operator uses the established physical reset/power-cycle procedure. The benchmark itself does no USB/AUX polling, video update, PI weight transfer or SRAM write inside timing windows.

After completion and a quiet window, use the existing capture tool to preserve the original save/ROM/ELF and console/cart identity. Generic schema extraction may reject this new schema; its result is not the acceptance gate. Then verify without another physical run:

```sh
python3 experiments/t64_quality/verify_resident_block_physical_sram_v1.py --sram CAPTURE/telemetry.sav --rom /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol2_resident_block_v1_build4/resident_block_v1.z64 --elf /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol2_resident_block_v1_build4/resident_block_v1.elf --manifest /Volumes/NVM/Tensor64-Private/working/t64q1/hardware/sol2_resident_block_v1_build4/manifest.json --output CAPTURE/resident_strict.json
```

Incomplete, failed or mismatched captures reject; retain their raw evidence.

## Dense INT3 wire/export specification

`tensor64.dense-int3-tiles.v1` stores all code tiles first, then all BE FP16 scales. Tile order is column-tile-major, then row-tile-major. Each tile has eight groups of eight columns. Each group contains three bitplanes, least-significant first; each plane has eight row-mask bytes. Byte bit seven represents the group's first column. Signed QAT code `q∈[-4,3]` is stored as biased `q+4`. The dense consumer subtracts `4*sum(a)`, not the INT4 bias.

`pack_weights_dense_int3_v1` is a tested NumPy adapter to the existing exporter's FP32 scale rule, `max(abs(tile))/3` with its minimum scale. Round-to-even/clamp codes using that FP32 scale first; round the serialized scale to FP16 afterward. Host dequantized values match the incumbent nibble-aligned INT3 exporter bit-for-bit. Factorized head matrices must retain the incumbent deployed out×in orientation. Existing exporter/QAT code and queue are unchanged; a future exporter selects this explicit format ID and records bits, tile shape, planar scale offset and bias. Existing nibble decoders must reject the new format.

`rsp_dense_int3_proto.S` is a separate direct-entry unpack-only prototype, assembled but not executed. LPV loads row masks into high bytes; VMUDL shifts and VAND extracts bits; VADD forms biased codes. Four independent columns are staged to avoid result hazards. VMUDL clobbers the accumulator, so decode a group before its MAC chain and combine integer partials between groups. A production INT3 GEMV still needs activation/DMA integration, signed correction, accumulator combines, scale application and physical correctness/timing.

| ANALYTIC idealized cost per tile | INT4 existing unpack | Dense INT3 prototype plus prospective MAC chain |
|---|---:|---:|
| Decode VU operations | 96 | 704 + 8 spacing operations |
| SU vector loads | 16 | 24 |
| MAC instructions | 64 | 64 |
| Single-issue decode+MAC instructions | 176 | 800 |
| MAC/s at nominal 62.5 MHz, ignoring other costs | 181.8M | 40.0M |
| Perfectly hidden SU loads, VU-only ceiling | 200.0M | 41.2M |

The single-issue instruction cost is about 4.55× INT4 for this simple decoder. These exclude output extraction, stores, branches, scale/bias handling and DMA, so they cannot be used as console throughput predictions. The optimization tradeoff is real byte savings versus extra compute; unpack-once residency or a better fused kernel remains future work.

## Validation and continuity

- Host C: all block outputs/head logits match signed versus independent unsigned/split-dot paths; single-bit mutation, nonfinite input and shape failures reject.
- Python: 10 dense-INT3 tests, including all codes, wire boundaries, malformed data, LPV/VMUDL semantics model and incumbent-export parity; 11 SRAM tests, including valid timer wrap and deliberate evidence tampering.
- Native: INT4 ROM linked; separate INT3 prototype assembled. No emulator, physical capture or trained-model quality evaluation was run.
- Logs are retained under the artifact's `validation/`. Moshi launch reached Herdr, but that process was denied NVM access by macOS; checks ran through the current authorized tool session and could not stream into Moshi. No permissions or agent services changed.
- Luna xhigh workers handled packer/tests and the sibling-verifier scaffolding; parent wrote/reviewed the critical numerical core, RSP adapters and unpack schedule.
- Source boundaries: no existing N64 hot source, queue, training run or unrelated dirty/staged file changed by this increment.

Development log: isolated new files after the active-workstream audit; host checks passed; corrected native warning and prototype build flags; removed inherited fast-math; native build completed; tightened source/ROM identity validation. Next valid step is owner-approved physical execution and strict verification, not an automatic retry.
