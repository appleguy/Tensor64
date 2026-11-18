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

## Same retained answer bytes: both denominators, separately by finish

Compared the three actual student tokenizer JSONs against the same 179 raw
answer spans, without reading a sealed holdout. Reconstructed bytes from
native teacher IDs and required exact equality to the stored answer. Four
spans fail that check (3 EOS, 1 limit); no text was repaired or emitted. All
175 remaining answers round-trip losslessly under each student tokenizer.
Only ordinary text starts are included below; begin/end markers are not
inserted to inflate coverage.

| Finish | Vocab | Shared / student positions | Shared / teacher positions | Listed equal-piece mass on shared starts |
|---|---:|---:|---:|---:|
| EOS | 2K | 55.97% | 99.77% | 37.45% |
| EOS | 4K | 65.90% | 99.74% | 42.87% |
| EOS | 8K | 74.54% | 99.90% | 47.89% |
| Limit | 2K | 53.63% | 99.85% | 34.22% |
| Limit | 4K | 62.09% | 99.74% | 39.65% |
| Limit | 8K | 69.26% | 99.84% | 44.51% |

Saved mass represented by ordinary teacher pieces starting with the observed
first byte averages 88.94–88.96% (EOS) and 87.97–87.98% (limit) on shared
starts, compared with roughly 98% total listed mass. That contrast measures
how much the two projections differ, not which loss improves quality.
The 127 byte-bound EOS spans end in native ID 124900; that ID appears in
all 127 saved terminal top-32 rows, ranks first in 119, and has mean listed
mass 84.10%. This is a teacher outcome on EOS-finished spans only, not an
EOS label for capped spans or proof of a student EOS mapping. 4,117 raw
rows have recorded total just above one; maximum is about 1.0000503.
The audit scales down small overshoots for descriptive summaries, not for
certified KL or probability intervals.

**Decision:** the teacher-denominator coverage is not a trainable student
coverage number; at least 25–46% of text positions remain outside a
same-start objective even before template, mask, and candidate semantics.
Keep CE; prioritize source-bound SFT context and byte-event tests rather
than training a purported full-coverage REST arm. This analysis does not
read model logits, establish clean-record SFT masks, or choose a trained
vocabulary winner. Full counts and pins are in
`experiments/g2b_sft_design/posttrain/lfm3_answer_boundaries_receipt.json`.

## Actual archived SFT records and projected cache

Loaded the two retained projected caches with the training module's actual
document mask and packer. Both 4K and 8K use the same 175 records, in which
all literal prompts and think bytes agree with the native source. Only
58/175 answers preserve the native answer bytes (53/127 EOS, 5/48 capped);
the archival builder cleans answers. Even records with matching literal
bytes do not prove identical prompt framing, native context, or
autoregressive event semantics. All 175 records also carry the historical
`nemotron_teacher` label despite the joined LFM3 source. The builder now
accepts explicit `--teacher-family lfm3` and records the teacher tokenizer
hash; the historical default remains for existing Nemotron callers. The
archived artifacts were not rewritten. Rebuild and repin both records and
projected cache together before selecting on the corrected family.

| Vocab | EOS answer rows with KD / supervised | Capped answer rows with KD / supervised | Think rows with KD | EOS rows with KD / supervised |
|---|---:|---:|---:|---:|
| 4K | 21,456 / 22,646 | 25,918 / 27,538 | 5,906 | 49 / 127 |
| 8K | 18,760 / 19,854 | 22,974 / 24,440 | 5,311 | 49 / 127 |

No KD lands on masked labels, the think delimiters, or the capped final
label. All 53,329/47,094 projected rows preserved absolute target position
and candidates through the trainer packer at window widths 128 and 512 on
archive order. Think text and delimiters still receive CE, so this is not
an answer-only experiment; capped final EOS is ignored as a target, not a
claim about what separators a later packed context observes. The higher
projected coverage is heuristic, not in tension with lower strict-start
coverage. Label existing training as **conditional first-piece/projected
sparse CE**, not exact or REST-preserving KD. Two aggregate payload-pin
receipts sit beside `audit_lfm3_sft_cache.py`.

## Exact top-K ranks can sharpen the lower bound

When a score-time receipt certifies a **true full-head, unfiltered top-K**
row with exact probabilities, each omitted ID has probability no
greater than the smallest retained probability `tau` (ties allowed).
For a certified disjoint full-head event map, let `m_i` be the number
of omitted IDs in event i. Then the exact feasible event set is
`a_i <= Q_i <= a_i + min(tail, m_i*tau)`, with `sum Q_i = 1`.
The upper constraints are sufficient: independently split each
event's assigned tail among its `m_i` omitted IDs, none exceeding
`tau`. An infeasible total capacity rejects the claimed row. This
does not identify the true distribution if multiple completions remain.

The opt-in CPU reference minimizes `KL(Q || P)` over this box-constrained
simplex with a single dual scale: `Q_i = clip(scale*P_i, lower_i, upper_i)`.
A finite synthetic counterexample has a zero relaxed bound but a strictly
positive rank-capped bound, because the event preferred by the student
has only one omitted ID. An independent discrete enumeration matches
the capped solution on a separate fixture. The reference preserves
its original relaxed default.

Do not enable the exact-rank option on current LFM3 or Nemotron
caches: the former still lacks a certified same-context event map,
and the retained log-probabilities are rounded; comparisons with
uncertainty would need certified probability intervals. A future cache
pilot should bind the full-head mask, normalization, rank boundary,
probability precision and complete ID→event partition before counting
how often the sharper lower bound is informative. This is a CPU
identification test, not validation of the KD objective, corpus
quality, or a teacher promotion. Plain CE remains the control.
