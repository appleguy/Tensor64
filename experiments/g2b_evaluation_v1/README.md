# G2-B evaluation bindings v1

These files are a freeze candidate for PREREG row 5 of the G2-B design. They are not Lead-frozen and all outputs remain UNCLEAN until corpus admission and the Lead's freeze review.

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

## Important pending bindings

The T-42 round-one selector has no owner answers yet. The persona references use only the stated identity, truth-first, no-senses/no-memory, and child-safe constraints; they make no claim about an owner-selected style. The ten `seen` and ten `unseen` values in the gate panel are candidate strata only. Confirm each against the admitted TRAIN and phase manifests before freeze; the labels are not evidence of actual exposure.

T-34's G1(b) held-out panel and lock were absent when these files were authored. Exact prompt overlap with that future panel must be checked before freeze. The current T-34 public booth-menu questions were reviewed separately. SCO-873 has not yet returned its row-4 13-gram/MinHash check. No leakage clearance, training, GPU, console, or quality result is claimed here.
