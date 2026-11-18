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
