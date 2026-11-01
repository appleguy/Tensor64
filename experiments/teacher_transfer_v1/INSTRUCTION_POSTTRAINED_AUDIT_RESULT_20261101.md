# Post-trained instruction teacher → Ultra16K compatibility pilot (SCO-301)

**2026-11-01; state:** SOURCE-VERIFIED / HOST CPU TOKENIZER + SYNTHETIC PROJECTION; **NOT teacher weight inference, post-trained full logits, qualified target shard or student quality evidence.** Nov 30 campaign.

## Executed, pinned and read back

Student: unchanged Lightning-derived Ultra16K `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`, EOS 0, PAD 1, 16,384 outputs. Canonical copy: private `working/training_panel/convention_sco309_20261030/SCOPED_NATIVE_HANDOFF_v1/tokenizer.json`.

| Post-trained checkpoint (not Base) | Revision | Native tokenizer SHA256 | First-hop map SHA256 |
|---|---|---|---|
| nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | a9904d24bcc1d289a1950fa9d2b978c47cf903b9 | 623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7 | 8ff12a5bff6abe25b23a85459b7e9a2a8cf7f326ab370098a65f7052e7d1422c |
| LiquidAI/LFM2.5-8B-A1B | 5dd22602c2e9f6a097b1de4c4efe0658b605015c | 695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41 | 5dec972e94220e6db4235db0892a54c1fed039adfb94b9cec3500c9703ae5d80 |

Private immutable result: `/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101/audit-004/AUDIT.json`, SHA256 `3ea3a406cb15316a6afd180b644b06f3aa57f3188e045f4bd944ffc676200ee3`. The same private root retains pinned official model configs, source tokenizers and official chat-template files, plus an isolated CPython 3.12 tokenizer environment. Repo code `instruction_posttrained_tokenizer_audit_v1.py` is create-only and fails closed on changed input hashes. It has not loaded teacher weights, done GPU inference, or spent cloud credits.

## Numeric first-hop audit

| Statistic | Nemotron | LFM post-trained |
|---|---:|---:|
| Exact ordinary decoded-byte tokens | 16,382 | 16,308 |
| Source ordinary IDs mapped to shorter student byte piece | 113,690 | 108,585 |
| Source pieces strict-prefix of some longer student piece | 10,105 | 11,746 |
| Explicit residual source IDs | 999 | 3,106 |
| Source ordinary prefix missing | 0 | 0 |
| Full-vocabulary synthetic probability normalization | PASS | PASS |
| Native chat serialization and EOT pilot | 4/4 | 4/4 |
| Independent full ordinary byte-prefix readback | PASS | PASS |

These are **source-ID counts, not probability mass, accepted teacher targets, learning quality or latency**. Source-token byte-prefix events overlap, so the mapped first-hop mass cannot be asserted to be an exact student next-token categorical probability on arbitrary boundaries. Requires actual teacher-conditioned full logits, byte-boundary masks, residual/tail calibration and preferably bounded continuation or train-only byte-head challenger. A synthetic full-logit test checks code math but gives no fidelity estimate. Never normalize overlapping cylinder events as a categorical student distribution.

**Critical dual EOS semantics:** Nemotron official `config.json` EOS ID 2 (`</s>`) differs from actual instruction chat EOT ID 11 (`<|im_end|>`) and tokenizer eos ID 11; official chat template terminates assistant messages with ID 11 then an ordinary newline token. Nemotron supports official `enable_thinking=False`, with explicit `<think></think>` prefix. LFM chat EOT, tokenizer EOS and config EOS agree at 124900; rendered assistant message also has trailing newline. LFM post-trained reasoning template has `preserve_thinking` policy, not Nemotron's `enable_thinking` switch. Authoritative target-context scoring must use genuine native exact prefix and unspeculated forward, not strip hidden reasoning after scoring.

**LFM Base trap:** Historical Base tokenizer SHA `c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689` differs from official post-trained SHA although vocabulary, merges and added-token IDs match. The split/regex pretokenizer differs. Seven earlier and 21 additional quick string probes produced matching output IDs, which is **not a universal equivalence proof**. Full prefix replay must re-tokenize under post-trained regex and template. Previous 3,380 full-logit BF16/Q4 recordings are **Base**; not admissible post-trained teacher measurements. Historical LFM 24B posttrained authoring quality is not the nominated LFM 8B.

## Reproduction/verification

```bash
cd '/Volumes/NVM/AI Coding Projects/Tensor64'
export T64_INSTRUCTION_ROOT='/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101'
export T64_ULTRA_TOKENIZER='/Volumes/NVM/Tensor64-Private/working/training_panel/convention_sco309_20261030/SCOPED_NATIVE_HANDOFF_v1/tokenizer.json'
"$T64_INSTRUCTION_ROOT/.venv/bin/python" -m unittest discover -s experiments/teacher_transfer_v1/tests -p test_instruction_posttrained_tokenizer_audit_v1.py -v
```

Result: **six PASS**; tests independently verify every ordinary token's mapped byte prefix for both source vocabularies, all special IDs, no student PAD, synthetic conservation, four native chat/EOT fixtures, source hashes and fail-closed existing output/wrong student. Audit can be rerun with `--out "$T64_INSTRUCTION_ROOT/audit-NEW"`, with no overwrite of prior receipts. Keep raw maps/official source metadata privately through Nov30 + reconciliation; do not add them to Git.

## Source qualification and execution blockers

As checked 2026-11-01, C2 curriculum `ASSISTANT_REVIEWED_PANEL_v1` has 30 TRAIN / 40 inner-development examples with **30 pilot-only, zero production-approved**, `global_selection_confirmation_disjointness_verified=false`, `legacy_locked_eval_residuals_resolved=false`. Its own report disclaims independent human fact certification. Do not invent a second corpus or promote these records as clean/qualified teacher training. Qualification/accepted export remains SCO-309 + SCO-295 under C2. Source Worker A needs to bind exact teacher prefix, all assistant/EOT supervision, prompt policy, full logits, read-back and source eligibility.

WRX CPU/host launch: GPU1 may be nominally free, but latest reported WRX Lead undispositioned `nvlddmkm` event 1292984 (Oct 31 12:07 PDT) violates current 24h safety gate, and SCO-339 student's baseline evaluation takes priority. Mac/WRX existing model sessions, checkpoints and SC64 locks were not changed. No GPU model was launched. Conditional Runpod route uses existing SCO-299, $100 all-in ceiling, initial ≤$10 pilot, authoritative fresh billing and independent cleanup, and qualified experimental input; no spend this pilot.

## Exact next run (current existing owners)

1. **SCO-309/C2:** publish versioned accepted student-visible records with immutable split/family, source/author/critic/review/content hashes and exact assistant+EOT masks; explicitly mark any privileged-passage scoring a separate objective. Don't change existing source family or Ultra persona identity.
2. **SCO-295/Source Worker A:** adopt pinned **post-trained** SHA/chat/EOT policies, implement one unspeculated native-answer teacher-forced full-logit scorer window for both candidates; byte-align source/student endpoints and report valid-position mask, actual residual mass, retained topK/tail, throughput/VRAM/backend. Verify completed shard by independent readback. Reuse preexisting scorer/cache mechanics without claiming Base source hashes are valid.
3. **SCO-339 then SCO-302:** finish independent student quality floor and real 24–64 token text; train matched CE-only vs CE+qualified byte/soft target from same student init/budget. Log actual nonzero KD dose and compare source-family-disjoint quality, EOS, persona and N64 deployment cost.
4. **SCO-299:** only if safe local lease unavailable and source-qualified experiment exists, price/admit one cleanup-verified bounded Secure Cloud pilot with all-in receipt and targets/$; initial ≤$10, no credentials moved, no unbounded pod.
5. **Conditional**: 16K tokenizer transplant/healing only if valid target fraction or downstream quality invalidates adapter path. Production currently **native student + CE** by simplicity, with native-teacher adapter as an unproven challenger, not an evidence-backed final choice.

Current acceptance delta: official identities and static interface **PASS**; matched post-trained answer quality, real post-trained full logits, qualified shards, actual student-impact and retain-vs-heal quality decision **OPEN**. No claim of 1 committed N64 tok/sec from this work.
