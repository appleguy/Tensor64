# Convention replay and booth explainer

Run `tools/demo_video_v1/demo_video <session-dir>` from canonical Tensor64. This creates a shareable landscape MP4, a portrait prefix cut, and a one-page print PNG through the existing Markdown renderer. It does not publish them.

## Existing L110 dry run

The derived session is on NVM at `/Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session/`. Its `demo_video.json` names the original immutable inputs. These links open the actual files:

- [Artifact index](/Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session/demo_video/README.md)
- [Landscape MP4](/Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session/demo_video/demo-1080p.mp4)
- [Portrait MP4](/Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session/demo_video/social-30s.mp4)
- [Print PNG](/Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session/demo_video/booth.png)
- [Frame verification](/Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session/demo_video/verification.json)
- [Receipt field audit](/Volumes/NVM/Tensor64-Private/demo-video-v1/l110-session/demo_video/booth-bindings.json)

The capture is `working/t64q1/e2e_L110_v1/hw_run_engram_v2/capture/telemetry.sav` under Tensor64-Private. The regenerated `sim_expected_v1.json` and strict report show token and logit CRC identity passing separately. Ultra ledger L47 preserves the earlier mismatch; L59 explains the stale expectation and clears parity. The pipeline compares the actual token IDs and CRCs with the recorded replay rather than hard-coding either historical conclusion. It does not rerun a model.

The capture-derived receipt records 160 tokens over five prompts and a decode-only mean of 433.407624 ms/token. The frame clock uses raw Count `end` stamps, **including** measured inter-token gaps and prompt prefill, so its committed rate differs from the decode-only mean. The current capture's clock is nominal and uncalibrated; neither rate is presented as G1's host-timestamp acceptance result. The recording contains imperfect historical continuations, not a new convention-trained model.

The verified landscape is 1920 by 1080 at 30 fps; the portrait prefix is 1080 by 1920 and exactly 30 seconds. The landscape retains all commits, adds an ending hold, and runs about 90 seconds. G1/T-13 and parameter-count fields are visibly `TBD` until actual receipts/model-card fields are supplied. Packed **core** weight bytes come from the export manifest and exclude off-RDRAM Engram tables; they are not presented as total model parameters.

## Session sidecar

Create an NVM directory with `demo_video.json`. Paths are absolute or relative to that directory. The following is a schema example; filenames are placeholders, not claims that receipts exist:

```json
{
  "capture_label": "Recorded physical",
  "capture": "capture/telemetry.sav",
  "prompts": "prompts.json",
  "tokenizer": "tokenizer.json",
  "replay": "sim_expected_v1.json",
  "strict": "e2e_strict.json",
  "manifest": "manifest.json",
  "renderer": "/Volumes/NVM/AI_Coding_Projects/Tensor64/Markdown-Renderer/build/t64-md-preview",
  "bindings": {
    "model_parameters": {"file": "model_card.json", "pointer": "/parameters"},
    "model_bytes": {"file": "export_manifest.json", "pointer": "/blob_bytes", "unit": " bytes"},
    "g1_verdict": {"file": "g1.json", "pointer": "/verdict"},
    "g1_rate": {"file": "g1.json", "pointer": "/prompts/0/committed_tok_per_s", "unit": " tok/s"},
    "t13_verdict": {"file": "t13.json", "pointer": "/status"}
  }
}
```

Every displayed performance/size value on the booth sheet is read from JSON. `file` plus RFC 6901 `pointer` selects a field; optional `divisor` performs an explicit unit conversion, and `unit` supplies its label. Missing, null, malformed, or unsupported values become `TBD`. The field audit records each source, pointer, conversion, actual display, and hash. Receipt files are reread on each run. The automatic capture fields bind to the newly generated `capture_stats.json`, which records raw-capture-derived counts, clock, RAM, rates, and identity. Never type an observed number into the Markdown template. The default G1 rate pointer names the first prompt; change the pointer to an aggregate **only when that receipt actually defines one**.

`capture_label` names the source on the sheet; L110 uses "Historical L110". Set the new session's label when swapping captures. The label carries no numeric measurement.

SRAM input is the CRC-checked, complete T64HW02 envelope. Its build manifest is mandatory. Prompt text is decoded from the supplied tokenizer IDs, and the reconstructed prompt blob must match the build manifest hash. The tokenizer hash must match `prompts.json`. The strict report, when supplied, must match the capture hash and clock. The recorded replay must match the packed-weight hash. A source mismatch stops rendering.

English ByteLevel BPE tokenizers are supported. Unsupported tokenizers and invalid UTF-8 prefixes fail closed. A Markdown overflow also fails instead of clipping committed output. Count wraps are unwrapped in execution order; an ambiguous gap over a minute or two events colliding at the selected frame rate/speed is rejected. Use a slower speed if events collide. The output is labelled **REPLAY**; it is a host rendering of a physical capture, not a claim that the Markdown UI ran on the console. Pacing is never uniform or inferred from the mean rate.

## Optional console-video slot

Add `pip` to the session sidecar, with `path` naming an existing local video and `start_marker_seconds` naming the media timestamp of the first captured prompt's `wall_start`. The marker must be measured from the real recording. The same marker anchors both outputs; setpts applies the selected speed. Media is sought to that marker before compositing. The video occupies a reserved landscape side slot or a portrait bottom slot and ends when the source ends. There is no audio. An absent marker fails rather than guessing synchronization. Existing L110 has no console-camera source; its dry run has no PIP.

## Swap in T-13

1. Preserve the new run's raw capture, packed-export identity, tokenizer, sampler settings, prompt manifest, replay, G1 verdict, and physical receipt in a new NVM session directory. Do not overwrite L110 or manufacture missing timestamps.
2. If the producer still emits the E2E SRAM format, point the sidecar at its SRAM, build manifest, prompts, tokenizer, strict receipt, and matching recorded replay.
3. If it emits packed ABI v2 records instead, export the same **recorded Count values** to `t64.demo-capture.v1` JSON (below). Keep a hash of the original raw capture in the session's provenance. This is a schema adapter, never reconstructed pacing. G1 host timestamps alone do not supply Count commits: request the producer's Count records if they are absent.
4. Use `t64.cpu-replay.v1` from the packed CPU reference, with matching `run_id`, `prompt_id`, per-prompt `packed_export_sha256`, identical `sampler_settings`, token IDs and optional logit CRCs. The pipeline checks those identity bindings. For normalized JSON input, omit the legacy `strict` and `manifest` keys; keep the original producer receipts separately.
5. Point `bindings` at the real G1 result (`verdict`, per-prompt `committed_tok_per_s`), the T-13 physical receipt's actual status field, and the selected model card's actual parameter/size fields. Confirm the field audit. Do not reuse the L110 core-weight binding for the new model.
6. Add a measured PIP start marker if footage exists, run `demo_video <new-session-dir>`, inspect the outputs and `verification.json`, then print/share the generated artifacts through the authorized convention path.

Normalized capture shape (the bracketed descriptions stand for original measured values, not JSON literals):

```text
schema: "t64.demo-capture.v1"
run_id: same as packed CPU replay
ticks_per_second: [capture clock]
rdram_bytes: [capture metadata]
prompts[]:
  name: [prompt_id]
  text: [original prompt text]
  ids: [original tokenizer IDs]
  packed_export_sha256: [same as replay]
  sampler_settings: [same JSON value as replay]
  start_count: [uint32 prompt wall_start]
  tokens[]:
    index: [zero-based commit index]
    id: [committed token ID]
    start_count: [uint32 recorded decode start]
    end_count: [uint32 recorded commit end]
    logit_crc: [optional original CRC]
```

The booth sheet's offline/no-visitor-memory statement is the requested demo behavior, not a new privacy certification of arbitrary future capture software. No QR destination is invented; the print sheet leaves a visible placeholder.
