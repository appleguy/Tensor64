# b-tx1ci G6 integration verification — RESULT (tensor64-lead)

Date: 2026-11-24 (host-only CPU; no GPU, console, SC64, admission, worktree or repo edit).
Subject: branch A artifact `web-runs/t64-pebble-cache-resume-20261124/` produced by
`tensor64-max` (bead `b-tx1ci`). Verdict: **G6 met for branch A**. G7 open (branch B).

## What was verified, and by what

| reader | written by | relation to producer | result |
|---|---|---|---|
| `pebble25_resume_check.py` | me, before the artifact existed | schema published to the producer first | 0 failed / 5 checks |
| `pebble25_blob_probe.py` | me, from `BLOB_FORMAT.md` only | imports no lane code (struct + json) | 0 failed / 18 checks |
| negative control | me | corrupted copy in `tmp/opencode/probe-negctl` | 7 checks fail, exit 1 |

Commands (wall clock, host CPU):
```
python3 pebble25_resume_check.py .../t64-pebble-cache-resume-20261124      # 5 checks, ~0.1 s
python3 pebble25_blob_probe.py   .../t64-pebble-cache-resume-20261124      # 18 checks, 0.12 s
```

## What the probe adds beyond the producer's own flags

1. **Payload walk.** All four blobs re-parsed: magic, header length, exact file length,
   contiguous offsets from 0 to `payload_length`, no gap or trailing byte, and all **68**
   array hashes recomputed from the payload slices.
2. **Positions.** Every layer position equals `cut_position` (8 layers), for cut 64 and 96 on
   both variants — the invariant branch B is meant to recompute independently.
3. **Tokens bound to bytes.** `argmax(last_logits)` equals the first continuation token in all
   four cases (433, 1893, 270, 434), so the token list is anchored to stored values rather than
   typed into the receipt.
4. **Two-process logits chains.** The build run's `baseline_logits_sha256` and the restore run's
   `greedy.logits_sha256` agree 8/8 per case, elementwise, as two separately recorded lists.
5. **Witness tie.** Each of the 68 `.npy` witness files hashes to its recorded file sha, and its
   data section hashes to the array sha recorded for the blob — the payload equals the state the
   earlier process wrote to disk, not just the header's own claim.
6. **Prefix extension.** cut96's prompt prefix equals cut64's, and cut96's generated tail begins
   with cut64's 8-token continuation, on both variants.

Negative control (must fail, and does): one flipped byte inside `L0.ssm` of the 25M cut64 blob,
plus layer 3's position moved from 64 to 63 in the 10M cut64 blob. Re-run against the current
probe and re-issued receipts: **7 failures, exit 1** — `L0.ssm sha != recorded`, `receipt sha for
blocks.0.ssm disagrees with the blob`, `layer 3 position 63 != cut 64`, plus the file/header sha
and tamper base-blob checks that follow. The position-only trap is still detected on its own.

## Limitations recorded in `CONTRACT_REAL.md`

* The recurrent cache alone cannot resume: the blob carries 16,384 B of
  `continuation.last_logits`, labelled `not_persistent_cache`, and the 8-step continuation consumes
  it. "Cache resume" therefore means cache **plus** terminal logits. A cache-only variant was
  considered and declined.
* Fresh-process is a producer assertion (pids 64993 -> 65080, different `argv`). What is *not* an
  assertion is that restored arrays are bitwise equal to witnesses written by the other process and
  that both logits chains agree.
* No N64/RSP/SC64 claim, no timing claim; cache byte totals are host serialization sizes only
  (8,998,912 / 9,621,504 / 5,701,632 / 6,094,848 B).

## Receipt re-issue 14:48Z (RESUME_RECEIPT_25M.json / RESUME_RECEIPT_10M.json)

The producer re-issued receipts as two per-variant files (primary cut at top level, cut 96 in
`extra_cuts[]`), replacing the combined `RESUME_RECEIPT.json`. Re-verified against the new files:

* `pebble25_resume_check.py` — 0 failed / 2 checks (25M, 10M), blob shas unchanged.
* `pebble25_blob_probe.py` — 0 failed / 19 checks: 4 blobs walked, 68 array hashes recomputed, all
  positions == cut, 4/4 `argmax(last_logits)` ties, 21/21 tamper cases rejected with the base blob
  sha bound, 8/8 logits-chain agreement and 17/17 witness `.npy` payloads per case.

**Two defects found were in my verifier, not the artifact** (recorded because a verifier that
silently never ran a check is worse than one that fails):

1. `pebble25_resume_check.py` computed array width with `struct.calcsize(dtype)`, which cannot
   parse numpy dtype strings, so every `bytes == product(shape) * itemsize` comparison failed on
   `<f8`. Fixed with an explicit numpy-dtype parser. This check had never produced a valid
   comparison in the per-variant schema; the failure mode was loud, not silent.
2. The blob header names buffers `L3.v` (per `BLOB_FORMAT.md`) while my published receipt schema
   names them `blocks.3.v`. The probe now maps the two naming sets explicitly and requires them to
   agree one-for-one in both directions, so a rename cannot hide a missing or extra array.

Strengthened while there (structural only, not a numerical gate): `cache_bytes` must equal the sum
of the described arrays, `continuation_bytes` must equal the terminal-logits size, and positions
must be recorded for the primary cut either in the receipt or in `evidence/restore/` and be
all-equal-cut. The primary block omits `positions` while `extra_cuts` carries it; the evidence
artifact covers cut 64, so the requirement is met, but the asymmetry is worth fixing in the
generator.

## Bookkeeping

* `CONTRACT_REAL.md` §G6 updated (G6 met for A, G7 not yet met); `SHA256SUMS.txt` regenerated for
  that one line, `shasum -a 256 -c` 25/25 OK. Locator for the receipt updated to the two per-variant
  files.
* Bead comment added to `b-tx1ci`; mail `gc-wisp-poxtlk`, then the re-issue acknowledgement, to
  `tensor64-max` (accepted; keep the terminal logits; the 03:01Z rewrite in the b-9jicq.2 run dir
  was me adding the G6/G7 rows).
* Nothing written into the producer's run directory.
