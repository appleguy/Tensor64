# D640 sealed CE vs KD gate (t-train.41)

**Decision: NO-GO. CE stays incumbent.** `python d640_kd_gate.py` prints the first missing receipt: `challenger.teacher.tokenizer_sha256` (teacher LFM3 `7e226e34...` != student 8K `4918b865...`; ce051b957 pins cover only the student panel, and prefix audits refute LFM3 nesting, so same-byte support is not event probability).

Later missing receipts, in gate order: teacher checkpoint + chat-template sha; same-context ID->event partition sha; certified full-head unfiltered top-K rank/tau receipt (88fda630f bound needs it; legacy caches have rounded logprobs and no certified map); trained base/control/challenger checkpoint shas; fixed exposure (text bytes, optimizer steps); training-row hashes for leakage check.

Recipe (`d640_sealed_kd_recipe.json`): control = 8K LFM3 CE (KD off), challenger = one arm, same base, `sft_open.py` flags, seed 1996, 2 epochs, final checkpoint (no best-of), same records/steps/text bytes, KD w=0.5. Panel = ABI v2: 486 rows, 76,355 answer bytes, manifest 5d269974. Target event = certified common-byte event under the teacher's own tokenizer incl. REST; a tokenizer-matched teacher is the first thing that would unblock it.

Pass 2 hardening: the gate now always fails closed (`authorizes_lease`/`authorizes_promotion` = false, no lease trigger). `missing()` is a static shape diagnostic; SHA-shaped strings and self-declared booleans (full-head top-K, tail mass, same-context) are unverified claims. `paired_diagnostic` reports guard results on self-reported receipts (BPB gain >= 2.0%, CI lower > 0, no panel regression, clean-end delta >= -2 pp) and is diagnostic only; prelaunch certification and postrun acceptance are separate and neither is implemented.

Arms: same-tokenizer (teacher tokenizer == student) is the simple first arm; cross-tokenizer KD is the general scientific option but needs a disjoint-event-map certifier and is reported `cross_tokenizer_unsupported`.

Missing forks (`REQUIRED_CERTIFIERS`): byte-verified teacher checkpoint/template; recomputed ID->event partition; recomputed full-head top-K rank/tau/tail with probability intervals; recomputed training-row hashes vs sealed panel (`leakage()` is a helper, not yet wired to bytes); hashed trained checkpoints bound to run manifests.
Next trigger: build those certifiers (and a tokenizer-matched teacher or disjoint event map), then re-run; only then can a lease be recommended.
Test: `pytest test_d640_kd_gate.py test_compare_bpb_pair.py` (30 pass).

### Byte-derived SFT overlap screen

The [aggregate receipt](d640_retained_sft_overlap_receipt.json) binds the
recipe's exact SFT records and both ABI-v2 panel files. None of the 486
prompts or 486 answers exactly matched any of the 525 nonempty eligible
SFT text fields, raw or NFC/casefold/whitespace-normalized. For whole field
containment, all 474 in-scope prompts and 450 answers at least 32
normalized UTF-8 bytes also had zero hits. This includes supervised
assistant reasoning and answer fields; 48 incomplete records were not
discarded. It is an archive-only check, not evidence about paraphrases,
unseen pretraining/extra data, teacher exposure, or a future run's exact
training split. The records' `nemotron_teacher` family label is not
teacher identity; the existing retained-cache provenance audit
(`fc0fc645c`) separately compares original and projected LFM3 bytes.

Replay: `python audit_d640_sft_overlap.py RECORDS_JSONL SEALED_PANEL_DIR`
from this directory. The gate remains NO-GO/CE: an overlap check is not
an independently certified partition, top-K distribution, or run manifest.

### Native scorer capture path (no teacher run yet)

The llama.cpp prefill scorer now supports an optional **bounded** raw tap:
`--fullhead-out NEW_PRIVATE_DIR --fullhead-pos POS [POS ...]
--fullhead-source-sha INDEPENDENT_I32LE_SHA256`, in addition to normal
scorer arguments. Use one exact rendered document, a fresh legacy scorer
output, no sharding, prefetch, splitting or limit, and 1–16 decoder input
positions with known next labels. Generate the independent SHA from the
complete expected token stream (including the actual template/BOS tokens),
not from the capture itself. The command refuses a tokenizer/prefix drift
relative to that pin. It copies the complete native float32 row from the
batch-index-to-output-index map before top-K, rounding or async buffer
reuse. It writes a raw token tape, raw logits and a final rank-audit
manifest only for a completed capture. Default legacy scoring is unchanged.

The host test passes a deliberately permuted synthetic llama output buffer
through the real tap and then the directed-interval rank auditor; it also
checks that a missing/NaN row or wrong token pin cannot seal usable evidence.
This is not a real teacher receipt. The manifest alone does not bind the
teacher weights, actual template, scorer binary/flags, or a cross-tokenizer
event map. Next: obtain those independent pins and admission for one small
scorer probe, then verify the native capture and rank/tail independently.
The decision stays **CE / no KD launch**.

### Exact LFM3 GGUF chat input prepared — no forward pass

A tokenization-only preflight independently rendered the hash-pinned local
LFM3-1.7B Q5_K_M GGUF's embedded template on one authored neutral exchange and
ran the vocabulary-only tokenizer. The intended rendered tape is **26 tokens**
with exactly one template BOS. The old raw-document route (literal treatment
of control spellings plus manual BOS) instead produces **46 tokens**. Never
relabel a legacy row as chat-conditioned. The preflight hashes the whole
GGUF, template, tokenizer CLI executable, rendered text, scorer input and
exact i32le tape; the [receipt](../../../posttrain/lfm3_fullhead_input_receipt.json)
also pins three positions and their actual next labels. This pins the exact
GGUF specimen, not the upstream unquantized checkpoint or a student mapping.

Use `--fullhead-rendered-chat` only with the bounded full-head options and
fully rendered input; it parses special tokens, adds no second BOS, and still
requires the independently derived tape hash. All bounded captures now reject
overlength input rather than truncate. Legacy raw-document scoring is
unchanged. Replay the tokenization preflight with
`python -m experiments.g2b_sft_design.posttrain.preflight_lfm3_fullhead_input GGUF LLAMA_TOKENIZE`;
optional `--out` writes a fresh private input directory. No forward pass,
logits, evidence of transfer, or lease authorization. A future admitted
scorer run must still independently bind the inference library and execution
manifest, verify the full-head rows, and justify the shared cross-tokenizer
events before any student comparison. CE stays incumbent.

The local [ABI/vocabulary receipt](../../../posttrain/lfm3_scorer_abi_receipt.json)
checks native C offsets, field sizes, and aggregate size/alignment against
the scorer's ctypes layouts for model params, context params, and batches.
The retired `defrag_thold` slot is padding in this pinned header and does
not move its neighboring fields. With the library binary pinned and the
device list explicitly empty, the real scorer loaded the vocabulary only
(the runtime reported that it skipped tensors), and its actual C-backed
tokenization reproduced the exact independent **26-token** tape.
No model context was created. This does not validate decode, output-row
mapping on real logits, shared student/teacher events, or training transfer.
Recheck ABI and runtime dependencies separately on any actual scorer host.
