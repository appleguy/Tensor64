# SCO-140 / SCO-139 shard handoff

HOST / UNCLEAN. This interface supports the existing `t64_cache_hf` sparse NPZ
chunks (`t64-cache-chunk-v1`), not the unintegrated compressed codec proposal.
It does not establish LFM runtime parity or correct teacher conditioning.

Publish each payload atomically and its `.meta.json` last. Preserve native
arrays `micro`, `b`, `s`, `ids`, `vals`, `mass`, `tail`; micro ranges are half-open
and relative to the replay's `record_meta.start_step`. Sparse rows are unique
`micro,b,s` positions; IDs are unique and within the student vocabulary; values
are descending conditional probabilities with `sum(vals)+tail=1`. No projection
mass weight is applied. Rows below the manifest mass floor are invalid/CE-only.
Metadata must identify production `kind=chunk`, `rows`, `micro_lo/hi`, `top_k`,
`npz_sha256`, `projection_policy`, `projection_sha256`, `engine`, and the native
independent `verify` receipt. Smoke/sentinel chunks cannot be training inputs.

SCO-139 supplies a teacher JSON with exact `weights_sha256` (a file or documented
weight-set digest), `tokenizer_sha256`, `student_tokenizer_sha256`,
`projection_sha256`, `projection_policy`, and the exact `engine` object repeated
in every chunk. Add teacher revision, precision and runtime provenance there.
The student tokenizer must be the frozen Lightning `b6f63c50...` for this pair.
If K1 recommends LFM-derived tokenization, create a separate recipe and matched
CE control with new tokenization, replay and Engram inputs; do not reuse these
seed-1996 Lightning replay hashes for it.

Build the snapshot on the host where its relative paths will be consumed:

```text
python -m experiments.t64_quality.kd_shards_v1 \
  --record <frozen-seed1996-replay> \
  --chunks <complete-chunk-0.meta.json> <complete-chunk-1.meta.json> \
  --teacher <teacher-pins.json> --residuals <residual-list.json> \
  --student-vocab 16384 --mass-floor 0.001 --out <new-snapshot.json>
```

The command verifies file hashes, metadata, row bounds, duplicate rows/IDs,
finite probabilities, mass closure and the native independent-verification
receipt. It publishes validated manifest bytes with atomic no-overwrite linking.
It reads at most one decoded chunk at a time. It binds the replay metadata and
microbatch input hashes; the K1 report still must establish that each request
actually conditions on that replay, shared byte boundary and next-token row.
The adapter cannot infer that from a payload hash or a self-declared role.

Pass that file to `train_t64cs.py --kd-cache <snapshot.json>
--kd-semantics per-position --kd-lambda 0.5
--kd-lambda-schedule ramp-10-90-v1`. Use all other arguments from the frozen
matched recipe, with 15-minute checkpoints, two generations and PAUSE_ALL.
The snapshot must contain the full replay `n_micro` even with only a few target
chunks. Uncovered draws return zero valid rows. At least one valid labelled
position must receive nonzero lambda for this to count as a KD run.

The reader validates all payloads before training, checks each input draw hash,
and loads chunks on demand. Checkpoints bind the snapshot hash, next micro-draw,
shard hash/offset and excluded-target policy. New shards require a new run;
resuming an existing run with changed snapshot bytes is rejected.

Logs preserve the legacy `loss` field as last-microbatch CE. New `ce`, `kd`,
`mixed_loss`, `ce_contribution`, `kd_contribution`, `kd_valid_targets`,
`kd_labelled_positions`, and `kd_mask_cov` aggregate all microbatches of the
logged optimizer step. `kd` averages over valid labelled positions; `ce` and
`mixed_loss` use all labelled positions. Training still averages microbatch
objectives equally, as the CE control does; log weighting does not change that
recipe when labelled counts differ. `step_seconds` covers that update; the
existing `first_step_seconds` includes setup/compile. The initial recipe keeps
the CE control's 100-step log cadence, so counts describe logged steps, not
every intervening update. Coverage for the frozen stream comes from K1's full
receipt; an exact whole-run lambda-weighted exposure must be computed from the
same manifest/masks and schedule, not extrapolated from sparse log rows.

Run metadata, checkpoints, PAUSED and progress records carry HOST / UNCLEAN and
the manifest residuals. Physical N64 behavior, GPU memory/throughput, teacher
quality and CUDA shutdown/resume are not demonstrated by this reader.
