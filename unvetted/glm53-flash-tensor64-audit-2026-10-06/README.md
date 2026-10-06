# Unvetted GLM-5.3 Flash Tensor64 audit evidence

This directory preserves an **unvetted** read-only architecture audit run against Tensor64. Nothing here should be treated as accepted project findings until reviewed.

## Provenance

- Model: GLM-5.3 Flash Colibri
- Audit launched from the Mac Pro through an SSH local forward to the WRX80 Colibri service.
- Outer supervisor: `raw/wrx80-glm53-audit.py`
- Inner agent loop: `raw/lean-readonly-audit.py`
- Configured maximum: 20 model turns, 60 tool calls, 12 hours.
- Original prompt: `ORIGINAL_PROMPT.md`
- Canonical raw transcript: `raw/audit.jsonl`
- Human-readable transcript: `TRANSCRIPT.md`
- Completed assistant turns individually: `turns/`
- Request reconstruction notes: `REQUEST_CONTEXTS.md`

## Capture status

At bundle creation, assistant turns **1 through 8** were fully captured. The raw log contained request markers through turn **9**. If the highest requested turn is greater than the highest completed assistant turn, that request was in flight or disconnected before its assistant event was written.

The Mac-side audit supervisor and inner loop had exited by the time this bundle was assembled. This prevents the surviving Mac harness from automatically submitting another turn.

## Review warning

This material is intentionally under `unvetted/`. It contains model-generated intermediate analysis and tool outputs. Verify findings against current source and physical evidence before promoting conclusions into canonical docs.
