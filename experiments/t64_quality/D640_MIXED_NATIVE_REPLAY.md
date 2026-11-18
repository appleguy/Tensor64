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
