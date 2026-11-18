# D640 / LFM3: a censored-event KD gate, not a recipe change

The independent M1 follow-up correctly distinguishes the current conditional
first-piece sparse CE trainer from a trained REST objective. There is an
additional identification issue: **unlisted teacher tokens are not, in
general, the complement of listed student events.** For example, suppose two
cached teacher IDs carry .4 and .2 and are mapped to events A and REST. If the
uncached .4 can also map to A, a student distribution (.8, .2) can already
match the teacher. Automatically putting the .4 into REST invents target
(.4, .6), yielding KL .3819 nats instead of zero. The reverse-world example
(two or more omitted IDs whose mapping is exclusively REST) is a legitimate
bucket objective. A cache row alone cannot distinguish these cases.

`experiments/g2b_sft_design/posttrain/kd_censored_events_ref.py` checks an
externally specified, disjoint, exhaustive common-event partition. Aggregate
listed probabilities into lower bounds `a_i` (many teacher IDs may collide).
Fix `Q_i = a_i` for events with no omitted teacher preimage; distribute the
single unknown tail over the remaining events to minimize `KL(Q || P)`.
For free events the KKT condition is `Q_i = max(a_i, scale * P_i)`, with
scale chosen to make the distribution sum to one. This is a conservative
lower bound: it drops the individual omitted-ID top-K rank caps. It returns
a feasible witness for that relaxation, not reconstructed teacher logits.
The synthetic simplex test enumerates 5,151 allocations and independently
checks the active-set result. Full-head and singleton-complement cases reduce
to the exact event KL. Multiple possible tail destinations can make the
bound identically zero for a particular student row; do not confuse that
with validated teacher agreement.

Do not apply the reference to the production K32 cache yet. First certify
same-prefix student/teacher event semantics (especially EOS/EOT, whitespace,
UTF-8 boundaries and the unclassified LFM3 head rows), then audit identifiable
mass and zero-bound frequency on one same-sample nonsealed clean-answer
set. Report student-position coverage separately from teacher-position
coverage. If there is not enough informative coverage, stop rather than
making a REST claim from first-piece IDs. Keep CE as control; no trainer
change, model call, new data, GPU, or SC64 action.

## Native teacher vocabulary evidence

The retained LFM3 Q8_0 GGUF declares a tied 128,000-row head. All 125,033
explicit HF token strings match its per-ID table byte-for-byte; GGUF IDs
125033–127999 are the 2,967 numbered `[PAD<i>]` suffix entries, each type 5.
These are distinct from the declared padding control (124893); BOS is 124894
and EOS is 124900 in both metadata sets. This classifies the suffix in this
GGUF, **not** the runtime logit mass, byte-emission semantics, or end-of-turn
semantics of other control IDs. Do not map the suffix to ordinary text or EOS.

On the retained nonsealed answer-span cache (130 EOS, 49 limit; respectively
16,400 and 18,864 rows) and separately the 226-document FineWeb flat cache
(804,469 raw saved rows), no suffix ID occurs as a listed K32 candidate or
observed ID. This cannot establish zero suffix mass: the FineWeb scorer
normalizes the full native logit row before top-K. Neither the answer cache
masking policy nor the complete event partition is certified by this scan.
Keep the suffix's omitted mass unresolved until actual score-time treatment
is pinned. For the next coverage gate, use the answer cohort only, keep
EOS- and limit-finished spans separate, and bind the emitted native ID bytes
to student starts from the same answer before calculating event intervals.

Reproducible metadata-header and input SHA-256s, and aggregate counts:
`experiments/g2b_sft_design/posttrain/lfm3_head_ids_receipt.json`.
The header hash omits model tensor payload. No answer text is emitted.
