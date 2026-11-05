# g1score

`g1score` evaluates G1(a) from one host manifest, one SC64 capture, and one packed CPU reference replay. It does not use ROM-reported timing to decide throughput.

```text
g1score verify --manifest run.json --capture capture-dir --replay replay.json [--tier stretch|strict] --json
```

Exit status is 0 for `PASS`, 1 for a scored `FAIL`, and 2 for invalid input or usage. JSON includes per-prompt committed visible token counts, host-derived tok/s, token identity, optional logit CRC identity, RDRAM high-water, and named reasons. A logit CRC mismatch is reported independently and never changes the G1(a) verdict.

## Input contracts

The packed CPU replay contract is new because no SCO-591 output schema had landed in the repo when this command was written. The host timestamp contract is a minimal proposed `t64.hil-manifest.v0` for SCO-871 to adopt.

The manifest is JSON with `schema: "t64.hil-manifest.v0"`, a `run_id`, and exactly five prompt records. Each prompt has a unique `prompt_id`, `packed_export_sha256`, the complete `sampler_settings` JSON value, and `token_timestamps`: records of `{ "token_index": 0, "host_time": "2026-11-05T16:00:00.000000000Z" }`. `host_time` is the host-observed commit time for that token, in RFC3339Nano. The interval is measured from the first through last committed visible token; the reported rate is `(token count - 1) / elapsed seconds`.

The replay JSON uses `schema: "t64.cpu-replay.v1"`, the matching `run_id`, and five prompt records with `prompt_id`, `packed_export_sha256`, identical `sampler_settings`, `token_ids`, and optional `token_logit_crcs`. It must be produced from the same packed export and sampler settings named by the manifest.

The capture can be a JSON document with `schema: "t64.g1score.capture.v1"`, `run_id`, `rdram_high_water_bytes`, and prompt records containing ordered token records `{ "token_index": 0, "token_id": 17, "committed": true, "visible": true, "logit_crc": "00000011" }`. Only records with both `committed` and `visible` true are counted and compared.

It can also be a directory using the existing `scripts/u05_hardware_loop.py` layout: `metadata.json` plus `telemetry.txt` (the raw `telemetry.sav` may remain alongside them). The U05 metadata adds `g1score: { "run_id": "...", "rdram_high_water_bytes": 7000000 }`; token rows in `telemetry.txt` use `T64BENCH,G1_TOKEN,prompt_id=...,token_index=...,token_id=...,committed=1,visible=1` and may include `logit_crc=...`. Existing U05 artifacts do not yet carry these G1 fields, so SCO-871's producer must write them before they can be scored.

`--tier` defaults to `stretch` (8,357,228 bytes). The result always includes the strict secondary comparison (7,597,480 bytes). The verifier requires exactly five distinct prompt IDs, at least 128 committed visible tokens per prompt, at least 1.0 committed tok/s per prompt, 100% token identity, and high-water at or below the selected tier. Missing or invalid timestamps fail closed with a named reason.

## L110 evidence status

The private L110 artifact is `/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/hw_run_engram_v2/e2e_strict.json`, with its receipt and capture beside it. The current file records a 433.407624 ms/token ROM-tick-derived mean, 160/160 token identity, and five prompts (`france`, `nintendo`, `story`, `water`, `moon`) with 32 tokens each. It therefore fails the 128-per-prompt gate. Its paired `run_receipt.json` has only whole-run start/completion timestamps; there are no host timestamps per committed token, so 433.407624 ms/token is informational and cannot be used as the host throughput check.

There is a source-history conflict in the requested CRC expectation: `docs/research_notes/ULTRA_DECISION_LEDGER.md:47` records a CRC mismatch on `nintendo` and `water`, but line 59 says that result came from a stale simulator expectation and the regenerated strict artifact is bit-exact. The current `e2e_strict.json` reports CRC identity true for all five prompts. `g1score` does not rewrite that evidence to false. The old summary and current strict artifact need distinct provenance if SCO-591/SCO-871 later provide the inputs for a full historical rescore.
