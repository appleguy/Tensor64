# Convention demo package v1

This folder holds the G1(b) measurement instrument and the public convention booth materials.

## Held-out panel

The private, frozen 60-question G1(b) panel is still pending its authorized independent Qwen author. Do not substitute questions from this seat or treat the current package as a completed G1(b) panel. The raw panel and `leakage_denylist.txt` (normalized panel questions plus hashed five-token signatures) belong under `/Volumes/NVM/Tensor64-Private/working/convention_v1/`, outside Git. Keep them out of training, selection, development, prompt-building inputs, comments, and shared documents; downstream leakage checks must consume the denylist automatically without displaying or copying its contents. `panel.lock.json` in this directory may contain only non-question metadata: digest, count, topic shares, and overlap result.

## Scoring

`rubric.md` defines the separate factuality, coherence, EOS/length, persona-honesty, and child-safety axes. `score_panel.go` is a deterministic offline scorer. Its mechanical checks are screening evidence; semantic factuality and coherence still need a human review before a quality verdict.

Model-answer JSONL rows use `{"id":"G1B-001","answer":"...","eos":true,"student_tokens":42}`. `student_tokens` is the deployed tokenizer's count when available; without it, the scorer uses a clearly marked whitespace-token estimate. One output row per panel ID is required.

Run `go run persona/ultra/convention_v1/score_panel.go --self-test` for the required deterministic rejection checks. For scoring, provide `--panel`, `--answers`, and optionally `--out`; `--check-overlap --menu --denylist` verifies the booth menu against the frozen-panel denylist.

## Booth materials

`booth_menu.json` and `scripts.json` are public, trainable assets. Every displayed question and every on-screen scripted line carries the `scripted` label. `operator_crib.md` is a one-page booth reference; it distinguishes scripted copy from operator guidance.

After the panel is authorized and frozen, its questions and references remain separate from the booth menu. A zero-overlap check against the private denylist belongs in `panel.lock.json`.
