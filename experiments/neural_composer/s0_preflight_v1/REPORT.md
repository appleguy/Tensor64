# Composer S0/RSP0 recorded preflight — qualified in Ares

The host/Ares preflight meets its acceptance conditions. The completed capture
contains **19,203,600 stereo frames at 32,006 Hz: exactly 600 seconds**, with
zero independently detected sample-discontinuity suspects. The baseline CLI
exits 0; 20-ms gap, repeat, hold and delete controls each exit 1. This qualifies
the analysis dry run and the future physical protocol, within the detector's
stated sensitivity. It is not physical-console acceptance or proof that every
possible underrun is detectable.

## Completed evidence

Private root:
`/Volumes/NVM/Tensor64-Private/working/composer_s0_preflight_v1_complete/`.

| Receipt | Result |
| --- | --- |
| `capture_600.stdout` | ARES_EMULATOR; 19,203,600 frames; 32,006 Hz; GPU disabled |
| `capture_result.json` | Capture exit 0; 976 s wrapper wall |
| `job_result.json` | Capture exit 0; verifier exit 0; 999 s total job wall |
| `manifest_600.json` | Baseline pass; four negative-control exits 1; closed-file sizes and full hashes |
| Independent hash check | `zhash -c manifest_600_checksums.txt`: all 14 files match |

The frontend reports 934.354 s of emulator-loop wall; `/usr/bin/time` reports
976.87 s including initialization/teardown. Verification took 21.913 s.
The WAV is 76,814,444 bytes, SHA-256 prefix **`67bce98acf15`**. Full hashes are
in the private manifest and final `SHA256SUMS`. Audio, ROMs, ELF and native
binaries remain private; source and small receipts form the issue deliverables.

The recording starts at the first nonzero music sample, excluding 8,551 prelude
frames. It taps every DAC output sample immediately before Ares `stream->frame`,
including decay output if DMA is empty, before frontend resampling. Analysis
uses PCM only. The separately saved FIFO diagnostic is not acceptance evidence.
No GPU, WRX80, SC64, console, physical input, purchase or external fetch occurred.

## Timing, score, wraps and spectrum

The host reference is the existing renderer's same procedural 768-row,
32-second T64S score. Phase, attack, panning and noise synthesis differ, so
waveform identity is neither expected nor required.

- All 599 one-second spectral anchors pass: median cosine **0.95467**, minimum
  **0.94241**. Fitted alignment drift is **−343.76 ppm**, with anchor residual
  p95 **12.01 ms** and maximum **17.76 ms**. This is emulator/analysis alignment,
  not a measured physical DAC clock.
- The recording covers **18 complete 32-second wraps**. The 19 loop anchors
  include time zero; signed lag median is −80 ms, p95 +20 ms and maximum +30 ms.
  These accumulated offsets include drift and are not isolated wrap errors.
  The full sample screen finds no gap, held output, repeat or cadence suspect,
  including around wraps. Aggregate anchors cannot prove every note onset.

| Voice | Expected changes | Flux candidates | Median / p95 absolute offset |
| --- | ---: | ---: | ---: |
| P1 | 4,799 | 4,731 | 30 / 50 ms |
| P2 | 149 | 149 | 30 / 50 ms |
| TR | 2,399 | 2,397 | 20 / 50 ms |
| NO | 4,799 | 4,798 | 30 / 50 ms |

These are score-conditioned mixture spectral-flux proxies, searched within
−30/+50 ms using 64-ms windows and 10-ms hops. Their p95 hits the search bound;
68 P1, two TR and one NO changes lack a positive candidate. These are unresolved
proxy observations, not diagnosed dropped notes. Simultaneous voices are not
isolated stems. The counts and bounded timing do not establish sample-accurate
per-voice onset alignment; the physical protocol retains review.

Capture-minus-host normalized band differences are **+0.64, −0.34, +0.91,
+1.56, +2.08, −7.70 dB**, for 0–100 / 100–300 / 300–1,000 / 1–3k / 3–6k /
6–16k Hz. The largest difference is consistent with differing noise generation
(ROM periodic 32-sample table versus host pseudonoise), oscillator and attack
behavior; its individual causes are not experimentally isolated. Keep Ares's
band fractions as the physical comparison baseline. Stereo RMS is
**−27.74 / −28.51 dBFS**, with zero clipped samples.

There are no silent bars. **Idle noise floor is unidentifiable from this music**;
the future physical run requires a separate five-second connected idle capture
at the same gain. No physical noise-floor or listening result is claimed here.

## Independent controls and limits

Controls inject 20 ms at 301.123 s into copies of the complete recording.

| Control | Exit | Rejection evidence |
| --- | ---: | --- |
| Baseline | 0 | No sample suspects or automated failures |
| Gap | 1 | Both-channel silence at 301.12298 s, 19.996 ms |
| Repeat | 1 | Exact-repeat suspect at 301.12316 s, 7.999-ms detection window |
| Hold | 1 | Held samples at 301.12298 s, 19.996 ms |
| Delete | 1 | Useful recording shorter than 600 s; no sample suspect |

Delete rejection establishes duration sensitivity, not splice detection. Repeat
matching requires at least 8 ms, eight distinct stereo sample pairs, and a source
8–200 ms earlier. A separate cadence screen detects some low-diversity square
repeats: an isolated half-cycle extended >10% and >2 samples between three
matching ≥1-ms half-cycles, allowing ±1 sample. Silence starts at 2 ms and hold
at 16 ms; valid bass plateaus can approach 11.5 ms. Short, masked or other
low-diversity faults may escape. Exact PCM repeats do not survive analog
conversion; physical acceptance additionally requires spectral, wrap, onset and
full-recording listening review. Counters cannot clear a sample suspect.

## Source identity and prior repairs

The completed capture reuses the native binaries and S0/RSP0 ROM from the
corrected short run; no rebuild was needed for finalization. ROM: 229,376 bytes,
SHA-256 prefix **`d97896e9f1b3`**; frontend **`9503b2111dc3`**; analyzer
**`60093a7af6f6`**. Full identities are in `build.json` / `manifest_600.json`.
ROM text/data/BSS are 129,720 / 35,844 / 8,340 bytes. The build uses the
original procedural score and first-statement crash recovery, SDK VR4300/o64,
MIPS GCC 16.2.0. The detected host is M2 Ultra; frontend is arm64 with
`-mcpu=apple-m2`, analyzer Go 1.27.3 with `GOARM64=v8.5`.

The historical recorded 229,376-byte ROM has prefix `62fa8efc1c6e`; the rebuilt
ROM does **not** match it. Shared crash recovery changed in `80422a0b`, adding
96 text and eight BSS bytes. Restoring older crash source restored section
sizes but not the old hash: metadata after the payload also differs, and the
remaining historical difference is not fully attributed. Fresh build prefixes
also differ after moving staging paths. Do not substitute the historical ROM
or claim byte-identical reproduction. Reused Ares archives have pinned byte
hashes; inspected checkout `58368258` alone does not establish their exact
build revision.

Earlier work saved a real 20-ms square-repeat false negative, then added the
cadence regression and phase-independent rolling repeat keys. It also replaced
the incorrect VI-return guard with DAC-frame completion and an independent
`2*seconds+120` wall bound. The corrected eight-second capture and four controls,
unit tests, saved-capture regression, race check, vet and native ROM checks
passed in the prior run. Analysis code is unchanged here; those checks were
not repeated. Finalization checked completed receipts and all 14 manifest hashes.

## Preservation and closed execution cursor

Initial truncated evidence remains in `composer_s0_preflight_v1/`; the later
interrupted recording remains in `composer_s0_preflight_v1_resume/`, with its
38,797,312-byte file and zero WAV header untouched. Neither establishes the
ten-minute result. The complete root preserves the pre-finalization report as
`REPORT_before_finalization.md`; Git preserves earlier source. Retain all three
evidence groups with no deletion timer.

The replacement launchd job completed successfully, then launchd restarted its
wrapper repeatedly. The overwrite guard exited 2 without replacing any capture
or receipt; thus final launchd status 512 is a later refusal, not the recorded
capture/verifier exit. `launchd_final_status.txt` preserves that status and
`job.stderr` the refusals. The registration was removed; subsequent lookup
exits 113 (service absent). Future launches should use a one-shot plist with
`RunAtLoad=true` and `KeepAlive=false`, rather than restart-oriented submission.

**No recapture or further host work is needed for this issue.** The protocol is
dry-run qualified. A separate physical session still needs a verified independent
stereo input/marker route and Lane H release with SC64 exclusive admission,
ROM readback and immediate park. This result does not reserve or authorize it.
