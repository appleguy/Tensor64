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
