# S0/RSP0: one-session stereo capture protocol

This is a **future physical run**, not a console reservation or an acceptance
claim. This preflight has no GPU, WRX80, SC64, console, or physical-input actions.
**Long dry run pending:** the saved repeat false negative is fixed, and the
fresh eight-second Ares capture plus gap/repeat/hold/delete controls pass.
The prior long capture was interrupted before finalization; its replacement
runs independently under launchd with automatic verification. That 600-second
capture and controls must finish before this protocol is
dry-run qualified; see `REPORT.md`.
The existing `../AUDIO_ACCEPTANCE_PROCEDURE.md`, Lane H release, shared
`sc64_session` policy, ROM readback, private raw evidence, and immediate park
remain applicable. No purchase, firmware change, voltage change or power cycle
is proposed. Use the original procedural 768-row T64S score, not a trained song.

## Capture path specification

Use an independently verified **two-channel analog line input**, with consumer
line-level headroom, input impedance at least 10 kΩ, native stereo 48 kHz / 24-bit
uncompressed PCM, fixed gain, and an owner-compatible USB connection. A known
working 16-bit input can be evaluated, but record that substitution. The two
RCA outputs of the console's deployed AV path go separately to left and right
line inputs through appropriate cables. Do not use a microphone input, enable
phantom power, join two outputs with a passive Y cable, or infer capture from a
host playback/loopback device. Disable AGC, normalization, noise suppression,
enhancements, monitoring feedback and capture-app resampling.

Before reserving the console, verify the device's two real input channels,
native rate, lossless recording, timestamping and available disk space. Check
left/right routing independently with a known source. Set gain with a brief
bounded setup so music peaks fall between −12 and −6 dBFS without clipping;
retain the same gain for idle and music. Save device/driver/app versions, input
names, cable routing, clock source and every processing setting.

## Start chirp and USB time alignment

`analyze_capture chirp --out alignment_chirp.wav` makes one second of stereo
48-kHz PCM16: a 200-ms, 1–4-kHz swept sine at at most −12 dBFS followed by silence.
Route it through a **documented safe marker path** into the capture inputs before
music: an existing line mixer, an interface's documented hardware mixer, or a
source selector used only during the prelude. Preserve the console's independent
analog input path and fixed gain. A computer loopback marker is allowed only as
a labelled marker channel/path; it is never evidence of N64 audio capture. Do
not mix electrical outputs by shorting them together. If no safe marker route
exists, solve that capture-path detail before booking the session; do not modify
the hash-pinned ROM to add a chirp during this task.

The console runner logs both UTC and a monotonic host clock immediately before
playing the chirp and at USB upload/send/readback completion. Timestamp every USB
debug line on receipt, including `T64COMPOSER,READY`. Retain the raw log. These
are **host receipt timestamps**, not exact console execution timestamps. The
chirp locates the recording prelude; the first music attack and score sequence
locate music sample zero. Save both WAV frame indices and their uncertainty.
The chirp and USB event are a coarse cross-check, not sample-accurate USB/audio
synchronization. The repeating melody can make automatic offsets ambiguous:
review the initial attacks and use explicit `--music-start SECONDS`.

## Bounded run

1. Capture at least five seconds of **connected idle** from the same console
   output path and gain, with the already parked console. Save `idle.wav` and
   its hash. A disconnected input is not the idle baseline.
2. Acquire a Lane H release for **one** session containing upload, 600 useful
   seconds of music and teardown. The runner must choose a bounded timeout that
   actually includes those phases (for example, a released 660-second slot).
   Do not claim ten minutes from a shorter recording or silently exceed the
   released slot. Use the current shared lock and ROM-readback helpers; never
   perform physical operations outside `sc64_session`.
3. Pin committed source, build flags, ELF and ROM hashes. Confirm S0/RSP0 and
   first-executable-statement crash recovery. Use the rebuilt ROM identified in
   `REPORT.md`; do not substitute the older ROM solely because its size matches.
4. Start raw stereo recording before the marker and upload. Emit the chirp and
   retain its host/USB timestamps. Upload and read back the pinned ROM. Check
   READY reports 768 score rows and approximately 32 kHz output; confirm the
   four-voice configuration from the pinned source/build identity.
   The integer Ares DAC rate is 32,006 Hz; a native 48-kHz capture is expected to
   differ in rate and waveform.
5. Record at least **600 continuous music seconds after onset**, plus enough
   prelude/tail to keep the ends. The 32-second score crosses 18 full wraps.
   Do not alter gain, cables or processing during music. Retain raw PCM and full
   timestamped USB log. Service counters are diagnostic only.
6. Park/release immediately. Save console/cart identity when available, region,
   Expansion Pak state, readback receipt, timestamps, settings, all hashes,
   anomalies and uncertainties in private storage. No second run is implied.

## Analysis command and decisions

Build the Go analyzer for the actual analysis host. On the verified M2 Ultra:

```sh
GOARM64=v8.5 go build -ldflags=-s -o PRIVATE/analyze_capture .
PRIVATE/analyze_capture analyze \
  --capture PRIVATE/physical_raw.wav \
  --reference PRIVATE/host_reference.wav \
  --score PRIVATE/demo.t64s \
  --music-start MUSIC_ONSET_SECONDS --seconds 600 \
  --idle PRIVATE/idle.wav --require-idle \
  --out PRIVATE/physical_analysis.json
```

The reference is the existing host renderer's full **32-second procedural loop**.
Input may be integer PCM16/24/32, stereo, 8–192 kHz. Convert WAVE extensible or
floating-point inputs losslessly to supported PCM in a separate derived file;
retain and hash the original. The analyzer reports score-conditioned onset
proxies for P1/P2/TR/NO, one-second spectral matching, clock drift, residual
timing, wrap timing, six spectral bands, stereo levels, clipping and idle noise.
It fits slow clock drift rather than requiring equal sample rates or waveforms.

| Check | Rule |
| --- | --- |
| Useful duration | At least 600 music seconds after the reviewed onset |
| Independent discontinuity screen | No unexplained ≥2-ms both-channel silence, ≥16-ms held output, ≥8-ms exact repeat with ≥8 distinct stereo values and source 8–200 ms earlier, or isolated square half-cycle stretched >10% and >2 samples between three matching ≥1-ms half-cycles (±1 sample); counters cannot clear a suspect |
| Note sequence / event clock | Median one-second host spectral cosine ≥0.35; every one-second value ≥0.10; absolute fitted drift ≤1,000 ppm and anchor residual p95 ≤60 ms |
| Voice onsets | Review all four score-conditioned summaries and worst events against the 8-/600-second Ares baseline; these are mixture proxies, **not isolated-stem measurements** |
| Wraps | Review every 32-second transition, including the first/last; no new gap, repeat, missing event or unbounded timing step |
| Spectral envelope | Compare normalized 0–100 / 100–300 / 300–1,000 / 1–3k / 3–6k / 6–16k Hz bands with both host and Ares. Host noise and N64's periodic table differ intentionally. A new >6-dB band change relative to Ares needs explanation; it is not auto-normalized away |
| Levels | ≤0.01% clipped samples; left/right RMS difference ≤12 dB; confirm separate channels and their expected routing |
| Noise | Same-gain connected idle ≥5 s, each channel ≤−55 dBFS and music-to-idle ≥35 dB; inspect hum/DC and document any console-path limitation |
| Listening / attribution | Independently listen to all detector suspects, wraps and the complete recording. Zero **player-attributable** discontinuities; uncertain attribution is inconclusive, not a pass |

`passed:true` means the automated screens passed. Physical acceptance additionally
requires the routing, spectral, onset, wrap and listening reviews above. Exact
sample repetition does not survive analog conversion; analog repeated audio can
also hide under a repeated motif. The detector cannot establish zero undetectable
underruns. The square-cadence screen catches some low-diversity repeats, including
the saved 20-ms control; it cannot identify all of them. Short defects, other
low-diversity repeats, masked defects and
non-isolated voices are explicit limits, not evidence cleared by service counters.
List every suspect with time, duration, raw excerpt path, diagnosis and reviewer.
If capture-chain loss and player loss cannot be distinguished in this one session,
retain an **inconclusive** result rather than editing the raw recording.

Before using a new capture configuration, run the same CLI on copies with 20-ms
gap, repeat and hold injections. They must exit 1 for a sample anomaly; a 20-ms
delete must also exit 1. `verify.go` performs these controls on the complete Ares
capture. Their success demonstrates the stated digital sensitivity, not universal
analog fault detection.
