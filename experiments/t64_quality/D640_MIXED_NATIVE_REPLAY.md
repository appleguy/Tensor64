# D640 delayed-QAT packed native sampler replay

On the G5L2 D640/8K, E10, ctx256 delayed-QAT q50 bank, the native host
T75 sampler consumes all five T64MOE31 groups directly. It dispatches 19,890
packed GEMVs over 255 input positions (including the 128-ID prefix), and
selects 128 output IDs. It uses the actual exported input rows, rank-128
head, trained router, all experts, position data and SOL11 Engram bank.
Neither stale rehearsal weights nor expert snapshots are used.

The comparison widens 47 INT3 matrices to INT4 *without requantizing*:
independent NumPy unpack/rebias/repack, unchanged BE Q15 scales. That arm
uses the incumbent C INT4 kernel throughout. Packed and widened arms agree
byte for byte on all 1,048,576 head Q6 integers and all 128 sampler records
(including chosen ID, F32 logit CRC and Engram CRCs). The same-checkpoint
untouched INT4 export is a **different** arm; it diverges at sample 0.
This is host numeric parity for the storage encoding, not a quality result.

| Evidence | SHA-256 |
|---|---|
| Packed/widened full Q6 | `bd43ba37002f7ca39c6c42689d4bb96c14e69d4366a6064bd9e3f8805d8d7455` |
| Packed/widened sampler trace | `d238b30e5e84b4bc1205bb7c8bad4216596467d7d139de3179bf0bdd00d9e6d0` |
| All-INT4 sampler trace | `a640d86d1d6959ad0d7a9d2311cf482b909c9ecd5b950abd1edacc45a7e6c70e` |

Independent loader control: `scripts.g3_trained_assets.oracle_inputs`
on the widened/all-INT4 groups, followed by the unmodified staged legacy
host replay (binary SHA-256
`0a8a148c37ce6c3ca6129b6b527ec07a22f2b04db56f855c135de2177c1357c0`),
reproduced both complete text traces. Its legacy oracle blob and expert
bank are synthesized from those exact groups, not copied from the old run.

From the repository root, with the staged D640 T75 host source tree
and its tokenizer-bound prefix, and a fresh private destination:

```sh
python -m experiments.t64_quality.replay_d640_mixed_q15 \
  "$MIXED/manifest.json" "$MATCHED_INT4/manifest.json" "$STAGED_G5L2" "$OUT" \
  aeac0d009e59310c9c81014c69455dbaeca83a2a5e19338a6f5cb21de902a9d0
```

The runner checks pinned manifests and all files, and records source and
artifact hashes. It uses the compiler only for a local CPU executable in
the fresh output directory. No emulator, N64 guest code, physical timings,
console jobs or GPU jobs are part of the receipt. The existing guest still
does not consume T64MOE31; target kernel/layout linkage and a matching
target trace are separate next gates. This D640 work does not lift the
Falcon W8 hold.

## Offline VR4300 guest fixture

The opt-in stager now links a separate D640 ROM that reads `T64M31P1`.
This wire leaves dense INT3 and scales unchanged; the remaining 23 shared
INT4 matrices, 100 expert records, head and Engram projection use the
incumbent paired RSP code layout. Masked operations use VR4300 C Q6
arithmetic at both GEMV dispatch paths (including shared FFN tiles);
unmasked compute retains the staged RSP path. Both shared DMA completion
paths invalidate the CPU-read bytes before reuse. No whole-matrix widening
buffer is required.

```sh
python -m experiments.t64_quality.link_d640_mixed_guest \
  "$STAGED_G5L2" "$MIXED/manifest.json" "$FRESH_PRIVATE_OUT" \
  aeac0d009e59310c9c81014c69455dbaeca83a2a5e19338a6f5cb21de902a9d0
```

Use only the final checked receipt, not an intermediate ROM. An initial
unpadded link put layer/expert and head bytes in the SC64 USB debug window.
The final linker audit checks the boot TOC, both DragonFS indexes and all exact
payloads, then confirms no runtime-read span intersects USB debug or save
windows. The verified ROM is 66,093,056 bytes including a 6,553,664-byte
unread gap. This gap is cart padding, not model bytes or allocated RDRAM.
SHA-256: `ce7c95763f5e8513badc5d22cb39a485429af71a3c917830478e991d416da4fd`.

The receipt identifies the two required SD sidecars and their compiled
bindings. Media was **not** staged. This is a fallback correctness fixture,
not the INT3 RSP performance path; it has not been booted. Next: under
admission separate from Falcon lane 957, bind real media to the receipt,
capture complete `G3_SUSTAINED_TOKEN` records, and compare all 128
`index,input,id,crc` fields to the native trace before making a parity,
timing or peak-RDRAM claim.

The checksum fixture supersedes the verbose guest link. Its 128 compact
token rows are bounded by 8,940 bytes (8,663 for the native expected IDs)
before unrelated boot/profile records. It also emits the actual successful
packed call count after quiescence. Verify a future single-run capture:

```sh
python -m experiments.t64_quality.verify_d640_mixed_guest_trace "$CAPTURE" \
  "$GUEST/link_receipt.json" b774c9f725db2b641f9b75c93115aa8eac549ba28d341f3f2a5020f845048937 \
  "$NATIVE/receipt.json" 763f0bca14741735025d6d9106b068592f498a7f36bc737bded5fc459f15b1b1
```

The verifier rehashes the ROM and native trace/Q6; it demands the embedded
build ID, all ordered token rows, 19,890 packed GEMVs, 255 guard checks,
5,100 PI transfers, and the terminal pass. It checks capture **content**,
not acquisition provenance: an operator must separately bind capture,
ROM and SD media to the admitted job. Passing this tool is not a timing
or physical-media certificate. Tests use synthetic captures only.
