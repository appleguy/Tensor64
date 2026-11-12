Incomplete: committed the opt-in, source-bound SFT-A PI-cut variant on main; full Ares T75 parity and the physical 750 ms gate remain unverified.
Ledger: 140 tensor rows reconcile 13,786,880 nominal weight bytes/token against 13,765,338 bytes/token physically metered.
Lever: 693,248 bytes/token (677 KiB) omitted; ideal 36.107 ms saved, predicting 747.683 ms/token at 19.2 MB/s, not measured.
Checks: host T75 128/128 exact; all 10 bank layers and 100 possible selected experts byte-exact; Ares synthetic observed 13,093,632 PI bytes/step but did not finish parity.
Next: t64-hw-sonnet run the flagged ROM on physical N64, require T75 128/128 CRCs, guard/high-water and PI timing before adoption.

# Bead b-7bk: SFT-A per-tensor PI ledger and guarded resident variant

## Sources and state

- Authoritative baseline: physical ROM `e79a90fa75117f90fdcfcf665823a8acdb2d0304f94cfcd8b67629bcaabacf55`; `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/run-phys1/result.json`, `run-phys1/telemetry.txt`, and `build-phys/g5l2/manifest.json`. The trained bank group files are the `build/obj/fsroot/x5v6_core_0.bin` through `_4.bin` for that ROM. Measurements are from that ROM, **not from the new variant**.
- Baseline physical exactness: 128/128 T75 token IDs and full-logit CRC matches, mean **783.79 ms/token** (user's physical receipt). PI was active **715.66 ms/token**, or **91.3%** of the session (brief's aggregate), with 482.02 PI-only and 233.64 PI+queue wait. Measured `G3_PROFILE_IO` reports 13,765,338 B/token in its 128-token window, with its own 716.378 ms/token PI-window counter; the two timing scopes are not assumed interchangeable.
- PI rate **19.2 decimal MB/s**, fast DOM1 **(5,4,15,0)** already enabled, combined SC64 image gave no gain and showed −1.5% soak. No opportunity to claim those knobs again.
- RDRAM: **7,579,584 B** sampled high-water, **90.356%** of 8,388,608 B. Physical unallocated **809,024 B** is a *sampled* bound, not an allocation/fragmentation/stack guarantee.
- The older *conservative* research budget of 7,597,480 B would prohibit this allocation; it is **not** the actual build's guarded limit. Actual SFT-A builder records `X5V6_RDRAM_LIMIT=8357228`. Runtime heap/stack canaries still require successful guest checks, not spreadsheet inference.

## Exact generated ledger

Source-bound tools:

- `ledger.py` reads the physical build's manifest and real five bank binaries; verifies every group magic/record offset, matrix codes and scale lengths, four 2,048 B CPU-read tail vectors per layer, and one of ten routed expert slots.
- `g5l2_sft_a_tensors.csv` enumerates all **140 tensor entries**: 10 layers × (7 shared matrices + 4 norm/step vectors + 3 selected expert matrices). Entries include source file, byte offsets and ROM offsets, source SHA for shared tensors, expert index stride, original bytes, residency saved bytes, new PI bytes.
- `g5l2_sft_a_ledger.json` includes source ROM/ELF/group SHA-256 identities and reconciliation, measured physical `G3_PROFILE_IO`, and separate auxiliary traffic scopes.
- `verify_resident.py` reconstructs every original layer from **resident prefix + one PI middle span + resident tail**, comparing byte-for-byte all ten source and variant layer records, plus all **100** route-selectable expert records. Never assumes that the selected expert index is fixed.

| Class of weights streamed each token | Per layer B | Per token B | Save in this variant |
| --- | ---: | ---: | ---: |
| Attention Q/K/V/O (four matrix records including INT4 scales/alignment) | 330,240 | 3,302,400 | 660,480 from layers 0 and 1 |
| Shared FFN gate/up/down | 544,896 | 5,448,960 | 0 |
| Attention norm, FFN norm, step 0, step 1 | 8,192 | 81,920 | 32,768 from layers 0..3 |
| Selected expert gate/up/down, one route of ten | 495,360 | 4,953,600 | 0 |
| **Weight-bank PI total** | **1,378,688** | **13,786,880** | **693,248** |

These are exact *nominal model-bank bytes* on ten layer loads per step. The physical stream counter averaged 13,765,338 B/token due to its measurement boundaries (21,542 B/token below nominal); do not silently equate those denominators. Separately, a token embedding row is at most 272 B via its own cache, and eight 512 B SD Engram reads total 4,096 B/token outside the core-bank PI counter. Router, head and fused Engram weights are loaded once, not once per token.

## Ranking and price

Speed is the **optimistic bytes / 19.2 million B/s**, not a measured end-to-end win. Quality risk refers to altered trained values; implementation/runtime risk is separate. Scores are qualitative because no SFT-A perplexity or downstream evaluations are available for novel quantizations.

| Rank | Lever | Bytes/token removed | Ideal PI ms | Quality risk | Cost / deciding constraint |
| --- | --- | ---: | ---: | --- | --- |
| 1 | **Resident two entire attention prefixes + four full tails** | **693,248** | **36.107** | None: byte-exact | +677 KiB RDRAM, moderate guest pointer/DMA integration, sampled margin narrow; implemented |
| 2 | Resident only the first two full attention prefixes | 660,480 | 34.400 | None | +645 KiB RDRAM; simpler DMA and 32 KiB more margin; lower speed ceiling |
| 3 | Resident four shared FFN matrices in any four layers | 726,528 | 37.840 | None | +709.5 KiB RDRAM; only 82,496 B sampled absolute margin, more pointer/fragmentation risk |
| 4 | Overlap remaining CPU-only interval with PI | **0** | Up to 47.34 **wall-clock** ms | None if exact | High scheduler/RSP dependencies, cannot meet *byte* reduction; upper bound not additive to other overlaps |
| 5 | Reduce expert width 640 → 512 | 990,720 | 51.600 | Unknown after retraining | Trained-model surgery, retrain/distill, source-export and kernel shape change; not exact to SFT-A |
| 6 | Reduce shared FFN width 704 → 576 | 990,720 | 51.600 | Unknown after retraining | Retrain/distill, RSP tile and trained asset changes |
| 7 | INT4 → densely packed INT3 selected expert codes (scales retained) | 1,228,800 | 64.000 | High without retrain; uncertain after QAT | New RSP unpacker and validated decode cost; may lose speed despite reduced bytes |
| 8 | INT4 → densely packed INT3 shared FFN codes (scales retained) | 1,351,680 | 70.400 | High without retrain; uncertain after QAT | Same decoder and quant-aware retraining cost, higher systemic quality exposure |
| 9 | Move all ten norm/step tails only | 81,920 | 4.267 | None | Insufficient savings; good low-memory pilot but cannot reach target |
| 10 | Load fewer than one expert, or cut repeated-loop loads | **0 feasible** | **0** | Severe / invalid | Model already uses one selected expert per layer and reuses each layer across two loop passes; cannot remove a nonexistent second load |

Quantization savings assume ideal dense 3-bit storage of the existing INT4 code words while retaining original scale counts; **not supported by existing runtime**. Without retraining, narrower quantization or expert/FFN widths cannot be asserted to preserve model quality. Even the byte-exact resident variant has *hardware risk*: PI/IRQ timing, memory placement and precise pointer aliasing remain to be confirmed by the hardware seat.

## Flagged implementation and memory

`--g3-resident-prefix` is off by default in `scripts/build_g3_stream_decoder_v1.py`. It supports the guarded physical sustained paired three-slot ROM, plus an explicitly untrained emulator-only smoke path; source hashes and the ROM manifest bind its presence. `stage_resident_prefix.py` preloads two **330,240 B** prefixes and four **8,192 B** tails once before prefill and timed decode, validates hard ABI invariants, and redirects the Q/K/V/O matrix pointers and norm/step read pointers to exact resident data. For each layer it changes **one** shared PI transfer to start after the resident prefix and end before the resident tail; the selected expert DMA is unchanged. It frees resident allocation when the case ends and fails closed on geometry/allocation errors.

- Steady state proposed: **13,093,632 nominal B/token**, down from 13,786,880.
- Ideal transfer saving: **693,248 / 19,200,000 × 1,000 = 36.106667 ms/token**. Ideal end-to-end projection: **783.790 − 36.106667 = 747.683333 ms/token**; this omits additional CPU pointer overhead, scheduling perturbation, PI phase shifts and cold startup traffic. It is **not an observed 750 ms success**.
- Conservative additive physical highwater model: **7,579,584 + 693,248 = 8,272,832 B**, leaving **115,776 B** below 8 MiB; **84,396 B** below the active build RDRAM limit, *before* allocator overhead and unknown peaks. The older 7,597,480 B policy would fail. Do not use this as a stack/heap-fit proof.
- Initial preload itself transfers 693,248 B **one time**, outside timed tokens. For 128 generation steps it amortizes to 5,416 B/token and 0.282 ms/token if startup is included; per-token steady PI savings remain the reported 693,248 B.

## Verification and limitations

- **Trained physical-geometry ROM built successfully**: `/Volumes/NVM/Tensor64-Private/working/pi-bytes-750-20261112/build-resident-final/g5l2`. Final ROM SHA-256 **2ca416457a7de1ea4a33ba1f3b7483af5ba4f15d7c8efca5931ccf8da0bf80d2**, 66,715,648 B. No console or SD was touched.
- **Host T75 reference comparison**: 128 rows, entire text byte-for-byte equal to `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt` (SHA-256 `b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd`). This is a **host CPU trained-bank replay**, not the guest's new pointer path.
- **Bank geometry verification**: ten source layer bodies reconstructed identically and all 100 possible selected expert records matched. Focused Python tests pass (**4/4**); also `test_sustained_staging.py`, `test_resident_tail_manifest.py` and `test_t75_sampler.py` pass.
- **Ares**: The *trained physical T75 ROM* failed to complete under the generic Ares runner because full SC64 SD-bank service is not supplied; `run_ares_check.sh` expects a different, non-sustained `p5_steady` case and raises `KeyError`. The first synthetic ctx=256 smoke failed closed in preload because **693,248 B contiguous `memalign` failed**, with a larger synthetic BSS footprint. An emulator-only ctx=128 smoke passed preload and reached at least pass=32; comparing two 16-step interval PI counters gave **209,498,112 / 16 = 13,093,632 B/step**, exactly the ledger's variant prediction. The run timed out before a CRC-checked DONE envelope. **No Ares T75 CRC parity is claimed.**
- No full-ROM physical run has been requested or performed by this lane, and no adoption is authorized from these estimates.

### Reproduce focused checks

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
python3 -m unittest -v codesign/pi_bytes_750/test_pi_bytes_750.py
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_sustained_staging.py
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_resident_tail_manifest.py
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_t75_sampler.py
python3 codesign/pi_bytes_750/ledger.py \
  --build /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/build-phys/g5l2 \
  --physical-telemetry /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/run-phys1/telemetry.txt \
  --baseline-ms 783.79 --pi-mb-s 19.2 --output codesign/pi_bytes_750
python3 codesign/pi_bytes_750/verify_resident.py \
  --reference /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/build-phys/g5l2 \
  --variant /Volumes/NVM/Tensor64-Private/working/pi-bytes-750-20261112/build-resident-final/g5l2
cmp /Volumes/NVM/Tensor64-Private/working/pi-bytes-750-20261112/host-resident-final-t75.txt \
  /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
git diff --check
```

Full ROM rebuild flags: `--trained-export`, `--trained-checkpoint`, `--g3-architecture`, `--ctx 256`, `--g3-sustained`, `--g3-physical`, `--g3-t75`, `--g3-sd-extents`, `--prompts`, `--text-pad 4096`, `--moe-gap 4:1786048`, `--g3-resident-prefix`; complete input paths and preserved artifacts are in `/Volumes/NVM/Tensor64-Private/working/pi-bytes-750-20261112/`.

**Single next step:** t64-hw-sonnet should use its exclusive physical console lane to run the final flagged SFT-A ROM against the same 128-row T75 reference and check 255/255 memory guards, high-water and measured PI bytes/ms; keep the experiment disabled by default unless exact and ≤750 ms/token.
