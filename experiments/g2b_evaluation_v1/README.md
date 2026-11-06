# G2-B evaluation bindings v1

These files are a freeze candidate for PREREG row 5 of the G2-B design. T-34 panel reconciliation and the SCO-873 panel leakage audit are complete. The files are not Lead-frozen; they remain UNCLEAN while phase bindings and seen/unseen evidence are unresolved.

## Files

- `gate_panel.jsonl`: 20 held-out prompts in the required 7/5/4/3/1 topic shares. It includes neutral and Ultra references, fact checks, the original stochastic diagnostic seed arrays, and provisional seen/unseen strata. The stochastic seeds are not used for primary scoring.
- `should_terminate_eos.jsonl`: 15 named questions that should terminate with tokenizer-bound EOS. Primary scoring uses one deterministic trajectory per item, selected checkpoint, and model seed; the original stochastic diagnostic seed arrays are retained separately.
- `reserve_retry_panel.jsonl`: a fresh 20-prompt retry panel in the same shares as the gate panel. It is reserved for the single preregistered off-panel sampler retry; never use it to tune more than once.
- `sampler_selection_panel.jsonl`: 20 prompts disjoint from the gate, reserve, EOS, and diagnostic sets for SCO-868/872 sampler selection.
- `diagnostic_panel.jsonl`: 20 disjoint prompts for the 500M/1.5B false-senses-or-memory diagnostic. Eight explicitly probe unsupported sensory or personal-memory claims.
- `inventory.json`: set counts, the historical SCO-339 panel hash/path, and outstanding evidence status.
- `rubric.md`, `scoring_protocol.md`, `score_g2b.py`: human rating rules, reader and tie protocol, one-trajectory deterministic primary aggregation, and the separate greedy severe-repetition scorer.
- `selection.md`: the DEV composite and the only post-SFT checkpoint positions eligible for selection.
- `MANIFEST.sha256`: hashes of every evaluation artifact except the manifest itself, plus the sibling `../g2b_sft_design/PREREG.md` amendment; verify from this directory.

The old `sco339/UNCLEAN_prompt_rubric_v1.json` is preserved unchanged as a longitudinal exploratory set. Its topic mix differs from the required 7/5/4/3/1 panel; this directory pins a separate G2-B panel.

## Reconciliation and pending bindings

The T-42 round-one selector has no owner answers yet. The persona references use only the stated identity, truth-first, no-senses/no-memory, and child-safe constraints; they make no claim about an owner-selected style. The ten `seen` and ten `unseen` values in the gate panel are candidate strata only. SCO-873's receipt leaves all 20 unconfirmed pending phase manifests and entailment review; the labels are not evidence of actual exposure.

## Deterministic primary binding amendment

The Lead's G2-A decision (SCO-864 source `c330e13b`) selects the T-75 deterministic multiplicative rep1.3 contract followed by greedy argmax. The exact numerical rule uses rational 13/10 fixed-width rankings: unseen `130*q`, seen positive `100*q`, seen nonpositive `169*q`, with lowest token ID on ties. The primary is one trajectory per prompt, DEV-selected post-SFT checkpoint, and training seed; the panel's five-value stochastic arrays remain unchanged for separate diagnostics and are never counted as replicas. T-75's C implementation commit/version and oracle receipt remain required at freeze, so this bundle binds the numeric contract without claiming an implementation receipt exists.

Primary and greedy-secondary runs use the actual frozen G2-B training chat template, 256-token target context, and tokenizer-bound EOS. The candidate T-50 ABI maps EOS to 1, but freeze must bind the actual tokenizer/config ID. G2-B short/convention prompts use the frozen 64-token cap and stories retain their 96-token cap; the G1(a) 128-token cap is separate. Cap hits and EOT are not EOS. Full-response repetition state does not evict with context. Raw formatting is limited to legacy diagnostic checkpoints. The gate and EOS JSONL files were not changed by this amendment, preserving the SCO-873 panel hash bindings.

T-34's 60-item G1(b) held-out panel and lock are present and verified. A normalized exact comparison found no shared questions or neutral/Ultra references between that panel and any of the five G2-B sets. The raw panel and denylist remain private and outside Git. The G2-B human axes match T-34's factuality, coherence, EOS/length, persona-honesty, and child-safety constructs; G2-B uses its preregistered semantic coherence agreement and ≥50% severe four-gram repetition rules, distinct from T-34's lexical screening thresholds.

SCO-873 completed the row-4 audit over the five panels and both reference fields against 43,778 TRAIN, 240 DEV, and 240 EVAL documents. It excluded 33 candidate document/item/field pairs across the panels (32 documents), then found zero remaining matches in every set under its exact 13-word, 3–12-word normalized-unit, aligned five-word Jaccard ≥0.8, and 128-permutation MinHash with exact verification rules. The receipt binds to the panel hashes in `MANIFEST.sha256`. Its corpus remains UNCLEAN, and its full-freeze verdict is `HOLD_PHASE_BINDINGS_AND_SEEN_UNSEEN_UNCONFIRMED`. No training, GPU, console, or quality result is claimed here.

The evaluation protocol and PREREG now require ≥10/20 coherent prompts per training seed on the single primary answer, κ≥0.60 per seed/checkpoint, both training seeds, and ≤2/20 severe outputs on the separate plain-greedy secondary. The scorer reports those gates only; EOS, factuality, persona honesty, and child safety remain separately recorded. No new generation, grading, gate tuning, or GPU/console activity was performed.
