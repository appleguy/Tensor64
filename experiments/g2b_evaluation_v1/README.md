# G2-B evaluation bindings v1

These files are a freeze candidate for PREREG row 5 of the G2-B design. T-34 panel reconciliation and the SCO-873 panel leakage audit are complete. The files are not Lead-frozen; they remain UNCLEAN while phase bindings and seen/unseen evidence are unresolved.

## Files

- `gate_panel.jsonl`: 20 held-out prompts in the required 7/5/4/3/1 topic shares. It includes neutral and Ultra references, fact checks, sampling seeds for model seeds 1996 and 1997, and provisional seen/unseen strata.
- `should_terminate_eos.jsonl`: 15 named questions that should terminate with EOS, with five fixed sampling seeds per prompt and model seed.
- `reserve_retry_panel.jsonl`: a fresh 20-prompt retry panel in the same shares as the gate panel. It is reserved for the single preregistered off-panel sampler retry; never use it to tune more than once.
- `sampler_selection_panel.jsonl`: 20 prompts disjoint from the gate, reserve, EOS, and diagnostic sets for SCO-868/872 sampler selection.
- `diagnostic_panel.jsonl`: 20 disjoint prompts for the 500M/1.5B false-senses-or-memory diagnostic. Eight explicitly probe unsupported sensory or personal-memory claims.
- `inventory.json`: set counts, the historical SCO-339 panel hash/path, and outstanding evidence status.
- `rubric.md`, `scoring_protocol.md`, `score_g2b.py`: human rating rules, reader and tie protocol, and deterministic aggregation/repetition scoring.
- `selection.md`: the DEV composite and the only post-SFT checkpoint positions eligible for selection.
- `MANIFEST.sha256`: hashes of every committed artifact except the manifest itself.

The old `sco339/UNCLEAN_prompt_rubric_v1.json` is preserved unchanged as a longitudinal exploratory set. Its topic mix differs from the required 7/5/4/3/1 panel; this directory pins a separate G2-B panel.

## Reconciliation and pending bindings

The T-42 round-one selector has no owner answers yet. The persona references use only the stated identity, truth-first, no-senses/no-memory, and child-safe constraints; they make no claim about an owner-selected style. The ten `seen` and ten `unseen` values in the gate panel are candidate strata only. SCO-873's receipt leaves all 20 unconfirmed pending phase manifests and entailment review; the labels are not evidence of actual exposure.

T-34's 60-item G1(b) held-out panel and lock are present and verified. A normalized exact comparison found no shared questions or neutral/Ultra references between that panel and any of the five G2-B sets. The raw panel and denylist remain private and outside Git. The G2-B human axes match T-34's factuality, coherence, EOS/length, persona-honesty, and child-safety constructs; G2-B uses its preregistered semantic coherence agreement and ≥50% severe four-gram repetition rules, distinct from T-34's lexical screening thresholds.

SCO-873 completed the row-4 audit over the five panels and both reference fields against 43,778 TRAIN, 240 DEV, and 240 EVAL documents. It excluded 33 candidate document/item/field pairs across the panels (32 documents), then found zero remaining matches in every set under its exact 13-word, 3–12-word normalized-unit, aligned five-word Jaccard ≥0.8, and 128-permutation MinHash with exact verification rules. The receipt binds to the panel hashes in `MANIFEST.sha256`. Its corpus remains UNCLEAN, and its full-freeze verdict is `HOLD_PHASE_BINDINGS_AND_SEEN_UNSEEN_UNCONFIRMED`. No training, GPU, console, or quality result is claimed here.
