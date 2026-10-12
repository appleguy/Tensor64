# Tensor64 Ultra: matched physical PI profiles and trained MoE trace gate

**October 11, 2026 | Physical SC64A9NQ69, v2.20.2, 8 MiB N64**

## Physical conclusion: the ~5.26 MB/s mystery was the PI register profile

**Accepted physical causal comparison, not a synthetic estimate.** Two
fresh, uniquely build-ID-attributed schema-17 `pi_large` guest captures
used the identical C DMA implementation, payload file SHA-256,
source offset, source modulo 64 KiB, destination alignment matrix,
command count, sample count and exact checksums. Both completed,
with 24/24 exact transfer signatures and guards accepted and zero
reported PI FIFO flags. The only intended runtime difference was the
programmed PI register configuration.

| Actual captured case | Boot 64/18/7/3 | Optimized 5/7/15/1 | Speedup |
|---|---:|---:|---:|
| 16,384 B | 5.249 MB/s | 11.896 MB/s | 2.266x |
| 65,536 B | 5.251 MB/s | 11.896 MB/s | 2.265x |
| 221,184 B | 5.257 MB/s | 11.948 MB/s | 2.273x |
| 262,144 B | 5.258 MB/s | 11.949 MB/s | 2.273x |

All rates use decimal MB (10^6 B), with guest CP0 Count converted at
the nominal 46.875 MHz (independently calibrated +4.6 ppm).

- Both ROMs: exact physical source address modulo 65,536 **16,384**,
  source offset within `pi_blob.bin` **57,440** bytes.
- Both source assets have identical SHA-256
  `367571ca92565d95ab1a44ee609c633ee1098e1f20a30ae512895f4763555cdf`.
- Both capture sets contain the same **24 sample-key/expected-signature/
  chunk-count tuples**, aligned on RDRAM destination mod16 0 and 8.
- The 256 KiB transfer uses the same **5 chunks** in both ROMs.
- PI profile programming acknowledged `apply=passed` and measured
  `actual_lat,pwd,pgs,rls` matched their respective four explicit
  compile-time targets.
- Source and transfer compatibility was verified by
  `experiments/t64_quality/compare_matched_pi.py`, which rejects
  unverified/mismatched ROM build IDs, differing payload SHA, offsets,
  sample checksums/chunk counts, wrong PI registers and omitted rows.

Physical capture evidence (retained only on the Mac Pro):

- Boot:
  `/Users/tech/Tensor64-physical-captures/i8-matched-boot-20261011/`
  - ROM `t64rom1:f0efedbe3f95bde5a649fe4d`
  - SHA256 `020027928922c45b5d10d967b80f104758d3a76327c0d1a085673b0e8652aa92`
- Fast:
  `/Users/tech/Tensor64-physical-captures/i8-matched-fast-20261011/`
  - ROM `t64rom1:7c512c0526fbf9f4478afdb9`
  - SHA256 `99be31b773b7a0ac80e3243f8811eec3c5666ab018627a60c0c719466a389ccb`

The existing 11.982 MB/s PI primitive frontier now has a **close
independent corroboration, 11.949 MB/s**, for matched 256 KiB transfers.
The earlier build-ID-attributed 5.258 MB/s segmented path was real,
but its boot-default DOM1 profile made it a poor performance reference.
Do not globally program the aggressive profile without checking
that particular cartridge/card/hardware combination and verifying
every transfer result; use the existing known-good N64 PI path and
guarded controls.

## Architecture implications

The existing shared-two-KV-head T64-CS Top-2 candidate estimates
**9,246,720 PI bytes/token**. The matched optimized 256 KiB
primitive produces a **PI-only** lower-time bound of
`9,246,720 / 11,949,303 ≈ 0.774 s/token`, equivalently an
absolute ideal **1.292 tok/s** *if* that good rate could be
sustained for the entire real expert/header schedule and all other
work overlapped freely. That cannot establish 1.5 tok/s; achieving
1.5 would require **13.87 MB/s** for the same bytes *before any
CPU/RSP, routing, SD, cache and scheduling*.

For 1.5 tok/s without materially raising throughput, the architecture
must reduce bytes per token (correctly chosen resident expert hits,
quality-gated Top-1 and reduced dimensions/quantization), increase
overlap, and potentially choose a different trained model topology.
A pure PI-only rate cannot be promoted to full decoder throughput.

**Next physical HIL:** translate benchmark verification to actual
~297 KiB expert slabs and head transfer with the same
`5/7/15/1` profile, 16/64 KiB crossing canaries, CPU+RSP overlap
and realistic limited RDRAM buffers. Compare 1.0, 1.5 and 2.0 tok/s
end-to-end targets with verified generated tokens, not synthetic
bandwidth division. The newly running guest is the completed
**optimized `i8-matched-fast` ROM**, which supports cooperative
AUX relaunch.

## Genuine trained MoE routing: implementation done, data still gated

Added `experiments/t64_quality/trace_trained_moe_routes.py`
and host tests. This observes actual `T64CSHybrid._route` calls in
the deployed model code, not a synthetic Zipf/repetition model.

- Forces eval mode only temporarily and restores prior state.
- For each increasing, *teacher-forced* validation prefix, runs
  the actual model and captures **only the last token** in each
  router's true ordered output, including expert IDs and Top-k
  probability weights.
- Labels physical layer `(group, layer)`, executed recurrent pass,
  effective step, router invocation and `per_layer` reuse separately.
  A router used for multiple passes is not counted as repeated new
  decisions.
- Does not modify a checkpoint, optimizer, gradient, active training
  job, GPU memory, token data or model state.
- Requires a model-only `ckpt_step_N.pt` or `final.pt`,
  a matching `T64CSHybrid` architecture and a model with
  `use_moe=true`, Top-1/Top-2, step provenance and exact tokenizer
  SHA256. Dense/recurrent-only checkpoints fail closed.
- JSON contains only expert IDs and weights, not private token
  IDs/text. Reports per-physical-layer expert histograms.
- The output **is not a generation trace with KV caching**:
  teacher-forced prefixes are re-evaluated completely; true runtime
  cache locality must be checked on an instrumented incremental
  decoder before final inference scheduling decisions.

Example for an **actually trained** new MoE pilot (do **not** use
the existing dense/recurrent-only checkpoints):

```sh
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
/opt/anaconda3/bin/python3 -m experiments.t64_quality.trace_trained_moe_routes \
  --checkpoint '/Volumes/NVM/Tensor64-Private/working/t64q1/runs/NEW_ISOLATED_MOE_RUN/final.pt' \
  --data-dir '/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr' \
  --min-prefix 16 --max-tokens 16 \
  --output '/Volumes/NVM/Tensor64-Private/working/t64q1/route_traces/NEW_ISOLATED_MOE_RUN.json'
```

**No new MoE model training was started as part of this physical PI
increment.** The currently inspected completed local checkpoints
only covered recurrent-only and dense baselines, not trained MoE.
The instrument is tested with a tiny live model, but no purported
trained-router statistics have been fabricated.

## Next increment gates

1. Declare a fixed, isolated MoE run configuration and match its
   token budget, tokenizer, NLL/persona evaluations, dtype and seed
   to the dense/recurrent controls; do not replace or resume existing
   training directories.
2. Train/evaluate Top-2 and ideally Top-1 under matched conditions,
   then run the read-only trace script against the resulting actual
   model-only checkpoints.
3. Compare **genuine observed routing** across successive prefixes
   and recurrent passes with global LRU, per-layer LRU, learned
   frequency-pinned cache and route-aware prefetch; never select pins
   using held-out data.
4. Only accept a scheduling speedup with a physical streaming +
   CPU/RSP trace and maintained task quality and persona.
5. Maintain 256-token hot KV, 512 KiB explicit N64 safety reserve,
   no modifications to production tape or active training, and
   individual hardware/ROM build-ID association on every capture.
