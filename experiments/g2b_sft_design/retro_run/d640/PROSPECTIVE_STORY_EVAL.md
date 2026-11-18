# D640 prospective continuation: candidate evaluation panel

The private panel is separately authored for this comparison. The repository
holds only its hash and aggregate feasibility receipt. No model output was
generated. Use an independent evaluator who has not seen assignments or
prior outcomes; the author of the items should not grade this comparison.

- **Story coherence (12 raw openings):** Evaluate both freshly trained arms
  and retain the unmodified parent as a descriptive anchor. Freeze matched
  sampler, seed, input tokenization and generation cap. For the primary
  paired comparison, shuffle and mask the two continuations. Require
  continuity, causal progression, and a resolved local story goal together;
  report each individually as well as paired gains and losses. Length is not
  a success criterion.
- **Termination (12 separate stories):** Starter and authored ending are
  separate fields. Compare free-run EOS-before-resolution, EOS after
  narrative resolution, cap truncation and unexpected control
  separately. Obtain completion from blinded text ratings before joining
  the token tapes. Report EOS conditioned on each authored complete ending
  as a separate teacher-forced diagnostic; do not count model-generated
  text as incomplete just because it differs from the authored ending.
- **Retention (12 independent non-narrative prose samples):** Compute
  reference-only loss with the prompt masked, compare candidate minus
  control and each arm versus parent. This is a small in-domain sanity
  check for nonstory prose, not evidence of general capability retention.
  Keep a separate broader retention gate before promotion.

The preflight verifies raw-document template prefixes at ctx256, unique
declared works, and normalized eight-word disjointness within the new panel
and against the old exposed 12-opening panel. It does **not** check final
training arms, semantic contamination or parent exposure. Keep panel and
references out of training manifests. Requires independent content review,
audit against both exact training arms, wider retention confirmation, and
a separate launch gate. No launch is authorized by this receipt.

### Bounded source-overlap replay

The overlap gate now checks exact normalized training-document equality
against a panel part or a joined prompt/reference, and catches normalized
eight-word spans that cross the prompt/reference boundary even if
neither individual part contains the span. This matters for free text
which entered training as one document. The existing four-gram
containment, per-part eight-word and declared-work checks still apply.

The [diagnostic receipt](prospective_story_panel_overlap_diagnostic_20261118.json)
screens all 36 sealed rows (60 parts) against **2,048 Job31 training
documents, 96 Job31 validation documents, and 407 publisher candidates**
from the two pinned inventories. It flagged no matches. Each publisher
document was reconstructed at its pinned revision and verified against
both the catalog's source-file and extracted-text hashes. Input details
and replay are retained privately in `d640-panel-leak.XYx1EZ`. No
panel text was published or used as training input.

This does not clear the unknown incumbent recipe slice or certify
original parent pretraining, provenance, semantic disjointness, or
rights. Repeat on both final manifests before any admission, and keep
independent review and broader retention as separate gates.
