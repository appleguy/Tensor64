# Composer S0/RSP0 recorded preflight — long rerun pending

## Current continuation

**Acceptance remains pending.** The prior heartbeat's 600-second recording did
not survive its handoff: no `ares_audio` process remains, both completion logs
are absent, and its 38,797,312-byte WAV has an all-zero 44-byte header. Its
remaining bytes represent about 303 seconds of PCM, not a completed WAV. The
record establishes interruption before finalization; the exact terminating
signal is unknown. Preserve that file unchanged and do not run the verifier on
it or repair its header to claim acceptance.

A replacement job now runs independently under the single-use launchd label
`com.tensor64.t33.audio-preflight`. Its evidence root is
`/Volumes/NVM/Tensor64-Private/working/composer_s0_preflight_v1_complete/`.
`capture_job.zsh` uses the existing native frontend and analyzer, writes stdout
and stderr directly to disk, records child exit codes, then runs the full
600-second verifier automatically. It neither rebuilds nor changes the ROM.
The copied binaries/reference/build metadata come from the prior evidence root;
`stage` links to that preserved build. The frontend retains its 22-minute
monotonic capture bound. A single Paperclip monitor is scheduled 25 minutes
after submission, with one attempt and a 45-minute timeout. No external network,
GPU, WRX80, SC64, console or physical input is involved.

### Execution cursor

1. Inspect `job_result.json`, `capture_result.json`, `capture_600.stdout`,
   `capture_600.stderr`, and `verify_600.stdout`/`.stderr` in the **complete**
   evidence root. If necessary inspect `launchctl list
   com.tensor64.t33.audio-preflight`; do not restart or overwrite a live job.
2. Require capture exit 0, 19,203,600 frames at 32,006 Hz, verifier exit 0,
   `manifest_600.json` baseline pass and gap/repeat/hold/delete exits 1. Review
   every reported anomaly and the actual timing, spectral, wrap and noise-floor
   limits. A failed receipt is evidence to diagnose, not a reason to recapture
   automatically. Stop after two identical failures.
3. Only after qualification, update this report, README and physical protocol,
   upload refreshed deliverables, commit only the assigned directory and close
   the issue. Retain raw WAVs and binaries privately. Remove the exited
   single-use launchd registration with `launchctl remove
   com.tensor64.t33.audio-preflight` after saving its final status. The future
   physical session still requires an independent input and SC64 admission.

## Prior continuation — detector and capture-loop fixes

The saved false negative and capture-loop defects are fixed. **Acceptance still
awaits the new 600-second capture and its controls.** Host/Ares only: no GPU,
WRX80, SC64, console, physical audio input, network fetch or purchase occurred.

New private evidence root:
`/Volumes/NVM/Tensor64-Private/working/composer_s0_preflight_v1_resume/`.
The earlier evidence group below is preserved unchanged.

- Reproduced the saved repeat false negative with a real-capture regression.
  The copied 20-ms segment at 5 s has only two distinct stereo values; the
  previous three-value prerequisite excluded it. The injection stretches a
  291-sample square half-cycle to 349 samples at 4.992908 s (10.904 ms).
- Added a sample-only cadence screen: an isolated half-cycle extended >10%
  and >2 samples, bracketed by three matching half-cycles of at least 1 ms,
  allowing ±1-sample quantization. The saved repeat now fails for that suspect.
  This identifies some low-diversity repeats, not all possible copies.
- Replaced stride-dependent exact-match keys with bounded rolling keys indexed
  at every transition sample. Exact matches still require ≥8 ms and a source
  8–200 ms earlier, now with ≥8 distinct stereo values. Short low-level-count
  pieces of square tones can coincide naturally: a newly exposed 8-ms candidate
  near 2.958 s has lag 490 samples (about 65.3 Hz), consistent with the score's
  unchanged MIDI-36 / 65.4-Hz bass and piecewise square synthesis. Such
  low-diversity matches alone do not identify a copied block. The restriction
  and remaining blind spots are explicit in the CLI results and protocol.
- Removed the false assumption that each `cpu.main()` return is a VI frame.
  Completion now uses captured DAC frames; an independent `2*seconds+120`-second
  monotonic wall limit and the existing 30-minute parent limit bound failure.
- The fresh eight-second capture is 256,048 stereo frames at 32,006 Hz,
  frontend exit 0, emulator wall **11.920 s**. Its hash prefix `41d4ae8a6371`
  matches the prior short capture. Baseline exits 0; gap/repeat/hold/delete
  20-ms controls each exit 1. Receipts and closed-file hashes are in
  `manifest_8.json`. A reanalysis of the old capture's first 310 s also passes
  with zero suspects; that partial recording still cannot meet duration.
- Fresh S0/RSP0 ROM: 229,376 bytes, hash prefix `d97896e9f1b3`; frontend prefix
  `9503b2111dc3`. Native build tests pass. ROM text/data/BSS remain
  129,720 / 35,844 / 8,340 bytes. Its first 173,143 bytes match the previous
  fresh build; remaining bytes differ after moving private staging paths.
  The historical recorded ROM's exact hash remains unreproduced as below.
- On the detected M2 Ultra / 24 CPU cores, the frontend uses `-mcpu=apple-m2`
  and is arm64-only; the analyzer uses Go 1.27.3 / `GOARM64=v8.5`.
  Unit tests, saved-capture regression, race check and vet pass, including
  natural bass/mixed-square plateaus and a repeat off the old stride grid.

### Superseded execution cursor

At that handoff, the corrected frontend was recording `ares_600.wav` in the
resume evidence root; this job is now interrupted as documented above.
Do not hash, overwrite or analyze that WAV until the process exits and its
RIFF header is finalized. The job writes `capture_600.stdout` and `.stderr`
when it exits. A valid receipt must show 19,203,600 frames, rate 32,006 and exit 0;
its target is exactly 600 useful seconds from first music sample.

After completion, from this assigned source directory run:

```sh
go run verify.go /Volumes/NVM/Tensor64-Private/working/composer_s0_preflight_v1_resume 600
```

This must produce `manifest_600.json`, baseline exit 0 and gap/repeat/hold/delete
exits 1. Read the final metrics and every suspect; update the current report,
README and protocol qualification, preserve the final closed-file hashes, upload
the refreshed report/code bundle, commit only this directory, and close T-33 if
all host/Ares acceptance conditions pass. Do not treat the prior 310-second run
or the short controls as the final long-run result. No owner decision is needed.

## Initial run — historical findings

The following records the earlier incomplete run; its detector-failure status
is superseded by the continuation above. Its 310-second duration and raw evidence
remain valid historical results.

**Acceptance is blocked.** A CPU-only Ares build, host reference, sample analyzer,
tests, chirp generator and physical capture protocol are implemented. The long
run produced **310.289 seconds, not 600**, and the current detector **misses a
20-ms repeated segment in the actual capture**. No physical acceptance, zero-
underrun certification, GPU run, WRX80 action or console access occurred.

The issue's stop-after-two-identical-failures rule ended repeat-control retries.
The platform then interrupted the run; the retry heartbeat preserved these
results and completed the evidence/commit handoff without restarting tests that
had already failed twice.

## Build and source identity

The recorded S0/RSP0 artifact is 229,376 bytes, SHA-256 prefix `62fa8efc1c6e`.
The fresh private build is also 229,376 bytes, prefix `a688cca7852c`.
It uses S0/RSP0, the original algorithmic 768-row / 32-second T64S score, and
first-executable-statement crash recovery. Native parser, sample clock, synthetic
GRU geometry, RSP packing/reference, fixed-point arithmetic and SHA tests pass.

The shared crash-recovery source changed in `80422a0b`: it adds a pre-crash cleanup
hook. Compared with the older ELF, this rebuild adds **96 bytes of text and
8 bytes of BSS**. Rebuilding with historical crash source from `41c2b927` restores
the older section sizes and symbol addresses, but yields prefix `ff0c90a1762b`
rather than the recorded hash. Its first byte difference is at ROM byte 173,047,
after the preceding identical payload; embedded symbol/debug metadata also
differs. The remaining historical hash difference is **not fully attributed**.
Do not equate either rebuild with the recorded ROM. The capture uses only the
fresh `a688cca7852c` ROM, without an SRAM header or chirp patch.

Installed MIPS GCC is 16.2.0; SDK flags select VR4300 / o64. The host is Apple M2
Ultra / arm64. The CPU-only Ares frontend compiles with `-mcpu=apple-m2`, and the
Go analyzer has verified `GOARM64=v8.5` build metadata and arm64 disassembly.
Existing Ares static archives are reused from the local `t64-rsp-profiler`
checkout, whose inspected HEAD is `58368258`; their actual byte hashes and
selected AI source hashes are in `build.json`. The reused archives' exact build
revision is not established by that checkout label alone.

## What was recorded

The frontend disables GPU acceleration and uses no window, host audio device,
SC64 transport or global emulator settings. A private AI translation-unit copy
adds a tap immediately before `stream->frame` in `AI::main`, after `sample()`.
It records **every DAC output sample**, including decay output when DMA is empty,
before frontend resampling. Acceptance analysis reads only the PCM sample stream;
the separately retained FIFO diagnostic cannot clear an underrun.

| Run | Result |
| --- | --- |
| Short boot | 256,048 stereo frames, 32,006 Hz, exactly 8 s; emulator wall 12.708 s |
| Requested 600 s | 9,931,124 stereo frames, 32,006 Hz, **310.2894457 s**, 39,724,540-byte WAV; emulator wall 489.512 s; frontend exit 7 |
| Duration failure | `requested_600_analysis.json` exits 1: capture shorter than required music duration |
| Partial descriptive analysis | `partial_310_analysis.json` passes the current automated screens for the first 310 s; this cannot establish acceptance because the repeat control fails |

The long-run guard uses `60*(seconds+15)` calls to `cpu.main()`. Its assumption
that each return represents one 60-Hz frame is false in this execution: the DAC
sample count reaches only about half the target before the guard fires. This is
a **capture-harness truncation**, not an observed player underrun. Replace that
guard with a DAC-frame target and an independent bounded wall timeout before
another long run. Preserve the current failed WAV instead of overwriting it.

The host reference is the existing `audio.py` renderer applied to the same
32-second procedural T64S score. It intentionally differs in phase, attack,
panning and noise: the ROM repeats a 32-sample noise table; the host advances a
pseudorandom generator. Bit-identical waveform comparison is inappropriate.

## Partial measurements and their limits

For the first 310 seconds, the current sample detector reports no suspects.
This is **not reliable evidence of zero repeats**, because an injected repeat
escaped it. Median one-second host spectral cosine is **0.95490**, minimum
**0.94241**. The fitted spectral alignment drift is **−343.3 ppm**, with p95
anchor residual **11.60 ms**; this is an emulator/analysis alignment estimate,
not a physical DAC-clock measurement. Nine complete 32-second wraps are covered.

| Voice | Expected changes | Flux candidates | Median / p95 absolute offset |
| --- | ---: | ---: | ---: |
| P1 | 2,479 | 2,452 | 20 / 40 ms |
| P2 | 77 | 77 | 30 / 50 ms |
| TR | 1,239 | 1,239 | 20 / 50 ms |
| NO | 2,479 | 2,479 | 30 / 50 ms |

These are score-conditioned **mixture spectral-flux proxies**, found within a
bounded −30/+50-ms search. They do not isolate voices or prove every expected
onset; the missing P1 candidates remain unexplained. The 64-ms analysis window
and buffer-boundary sequencing limit timing interpretation.

Capture-minus-host normalized spectral-band differences are **+0.30, −0.60,
+0.82, +2.29, +3.23, −6.84 dB** for 0–100, 100–300, 300–1,000, 1–3k, 3–6k,
6–16k Hz. Stereo RMS is **−27.51 / −28.20 dBFS**; no sampled clipping is found.
There are no silent bars, so neither the music nor its host reference identifies
an independent idle noise floor. The physical protocol requires a separate
five-second, connected, same-gain idle recording, supported by `--idle` and
`--require-idle`.

## Negative controls and verification

The original oversensitive detector rejected legitimate square-wave bass
plateaus. The fixture's lowest bass can legitimately hold a value for about
11.5 ms; the current held-sample threshold is 16 ms, while both-channel silence
starts at 2 ms. A synthetic natural-bass regression now passes.

The current repeat detector hashes a short prefix and confirms an eight-ms exact
match, looking back no more than 200 ms and requiring varied stereo samples.
Despite passing its generated noisy-fixture unit test, it **passes** the actual
eight-second Ares recording after a **20-ms repeat at 5 s**. Two consecutive
actual-capture control attempts returned exit 0 instead of the required exit 1.
The latest failing pair is retained as `injected_repeat_8.wav` and
`negative_repeat_8.json`. A short-prefix collision/overwrite or low-diversity
match selection is a plausible cause, not a confirmed diagnosis.

The actual eight-second gap control exits 1. Earlier hold/delete controls also
exit 1, but their retained receipts predate the last detector changes and are
not presented as final-version validation. An early `manifest_8.json` similarly
belongs to the superseded detector and included a then-live capture: **do not
use it as the final hash manifest**. The final `SHA256SUMS` hashes closed files.
The verifier now selects only its own closed capture/control files for hashing.

`go test ./...`, `go test -race ./...` and `go vet ./...` pass. Tests cover WAV
16-/24-bit decoding, malformed inputs, FFT numerics, synthetic gap/repeat/hold,
trailing silence, gain/rate changes, natural bass plateaus and idle-noise rules.
Those unit checks do not override the failed real-capture negative control.

## Evidence, handoff and next action

Private evidence root:
`/Volumes/NVM/Tensor64-Private/working/composer_s0_preflight_v1/`.
The eight-second WAV hash prefix is `41d4ae8a6371`; the truncated long WAV is
`7c89ac9c0dc9`; the host-reference WAV is `f2f447f72e71`. Full hashes are retained
in `SHA256SUMS`.
Retain this entire group: raw WAVs, injected WAVs, host reference, chirp, ROM/ELF,
private source snapshots, compiler argv/stdout/stderr, Ares hook and executable,
analysis JSON, `build.json`, `SHA256SUMS`, and issue/closeout receipts. No deletion
timer is set. Raw audio and binaries are not committed.

The initial execution's measured wall time was **1,069.606 seconds** before the
platform interruption; the final issue comment includes the retry/closeout
wall contribution. The long emulator run itself took **489.512 seconds**.

The next assigned seat should first reproduce the saved repeat false negative
without a new capture, replace the fragile matching logic with a failing
regression for that case, and qualify gap/repeat/hold/delete controls. Then fix
the frontend's VI-return guard and record a new, separately stored **600-second**
capture. Re-run the same analyzer and update this report with every anomaly's
diagnosis, actual hashes, onset uncertainties, wraps and noise-floor limits.
Only then is `physical_protocol.md` dry-run qualified. No procurement, owner
question, console reservation or physical action is needed to unblock this work.
