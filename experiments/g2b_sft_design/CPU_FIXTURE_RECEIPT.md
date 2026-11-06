# G2-B synthetic CPU fixture receipt

## Mixed admitted-document / synthetic-chat trainer canary

Tensor64 `be3918ab` exercises the actual CPU fixture trainer using four P1
TRAIN documents and two P1 DEV documents, checked against the pinned original
receipt, role manifests and each selected original-byte hash. Only TRAIN and
DEV are read; the reader explicitly rejects EVAL. The generated fixture also
contains **synthetic chat** for both roles. Its marker is self-declared and is
not an admission verifier; the bounded builder supplies the byte checks. The
fixture is in-memory, CPU-only and at most 100 updates; the production launch
refusal is unchanged.

Four updates yielded losses 9.6608, 9.6855, 9.6526 and 9.6577, gradient norms
0.666, 0.485, 0.679 and 0.645, and a DEV general NLL of 9.6822. Stable replay
counted 832 general targets, 63 synthetic chat targets, 129 masked positions
and 3 synthetic-chat EOS targets. After a checkpoint at update 1, three resumed
updates matched losses, replay state and final model weights exactly. The mixed
fixture TRAIN and DEV manifest SHA prefixes are `d733bd66` and `91aff4a5`.
Eleven focused tests passed, including the existing fixture regression; the
role-reader rejection test separately passed. Reproduce the mixed test with
the P1 corpus and current candidate tokenizer present:

```sh
env TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q -s experiments/g2b_sft_design/test_admitted_trainer_canary.py
```

This is **not** the full admitted-chat trainer canary, a 250K admitted-chat EOS
audit, production replay, source qualification, or a production launch. P1 is
UNCLEAN and its source mix is incomplete; approved phase chat is not bound.
The original receipt and earlier synthetic 250K audit remain below.

## Bounded admitted-document check

Tensor64 `b2c3dfd3` adds a separate model-level CPU check over four admitted
TRAIN documents and two DEV documents from the now-completed SCO-873 P1
admission. It pins the admission receipt and each full role manifest, verifies
the selected original-byte spans and their role, exclusion and rights fields,
and uses T-50's current tokenizer candidate. It does not open EVAL. The reader
rejects a changed manifest, a changed original span and a wrong-role row (one
test passed).

The P1 receipt SHA is `6889757488bd2401f390389a3efab136ff4e4a1859d4c3726b38476024a937e0`;
the tokenizer SHA is `21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c`.
Four document updates had finite losses 9.70417, 9.71465, 9.71156 and
9.69879, with gradient norms 0.87889, 0.80761, 0.99932 and 0.92956. Two DEV
losses were 9.68925 and 9.68921; all 256 byte alphabet entries round-tripped.
Three resumed model/optimizer updates matched losses, gradient norms and final
weights exactly. This is a tiny model-level document test, **not** the actual
trainer, a production replay, or a full admitted-data row-10 canary. No
admitted Q&A phase is bound, so this check does not test chat masks or a
250K-label EOS block. P1 is UNCLEAN and its all-DCLM coverage does not meet
the planned curriculum shares; the P1 report retains further residuals.

Reproduce on CPU from the Tensor64 root using Python with PyTorch, tokenizers
and NumPy:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.g2b_sft_design.admitted_cpu_canary \
  --corpus /Volumes/NVM/Tensor64-Private/working/corpus_admission_p1_v1 \
  --receipt-sha 6889757488bd2401f390389a3efab136ff4e4a1859d4c3726b38476024a937e0 \
  --tokenizer experiments/g2b_tokenizer/p1_v1/tokenizer.json \
  --tokenizer-sha 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c
```

## Earlier synthetic fixture

Trainer and fixture implementation: Tensor64 `62a2a399`. This is provisional
CPU evidence, not a freeze, a production launch command, or an admission
receipt. The fixture creates synthetic TRAIN and DEV manifests deterministically
inside the test temporary directory; its TRAIN manifest hash begins `f99d3474`.
The tokenizer is the provisional T-50 candidate `8db1fa4a`.

Tensor64 `d5fcf64d` binds the fixture's MoE dispatch and JIT elementwise
execution choices to its resume contract. A focused CPU contract test confirms
that changing either choice changes the contract. Version 1 fixture checkpoints
are consequently rejected; this is not a production resume implementation.

Tensor64 `ffa8a2e8` rejects `--rewarm-steps` in the CPU fixture: rewarming
changes the learning rate after a restart and breaks the identical-continuation
contract. The focused trainer fixture regression passed in a compatible CPU
environment. The environment originally named below is no longer present at
that path; the regression used the existing teacher-transfer PyTorch environment
with pytest installed separately under the agent scratch directory.

Run from Tensor64 main:

```sh
env TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python -m pytest -q experiments/g2b_sft_design
```

Result: 53 passed. The previously recorded compact synthetic chat sampler audit consumed one
250,000-label block with 5,000 EOS labels (2.0%). This was a separate chat
sampling audit using the same synthetic manifest as the optimizer test; it was
not 250,000 labels passed through the model. Document/chat mask and 256-byte
alphabet checks passed. The actual trainer completed four CPU fixture updates
with finite losses and gradient norms. A pause after update 1 and continuation
for three updates matched the uninterrupted run in logged losses, replay state
and final weights.
Validation used the separate synthetic DEV manifest, never `val.npz`.
In `73dccb51`, the trainer fixture can read validation batches from a pinned
synthetic DEV catalog. Its batches match the prior in-memory fixture, and it
rejects changed catalog hashes or bindings, non-DEV requests and a changed
catalog mode on checkpoint resume. The reader tokenizes one record at a time
and rehashes the catalog for each validation stream; the fixture still
materializes the manifests for its other checks. This is not yet a scalable
admitted-data or production DEV implementation.
The ledger independently checks speaker-aware masks on complete records;
tests reject supervised user or system text, omitted assistant targets and
an EOS that is not the final target.

With test-only thresholds of one unique label and a branch at completed step 2,
the trainer saved the unique-label checkpoint at step 1, saved and held the
branch at step 2, rejected an unacknowledged resume, and enabled Q15 on the next
update. The resumed fixture switches from the pinned stable to a separately
pinned decay manifest. Another pause during decay produced identical final
weights and replay state to an uninterrupted decay continuation. This exercises
boundary mechanics and phase changes on synthetic data; it does not verify the
production 5M/19,465 schedule.

At a second reduced boundary, the unique milestone and branch hold coincided
at step 1. The trainer saved the unique, branch and latest checkpoints with
both boundary flags set and QAT still off. It refused an unacknowledged resume
and rejected a modified checkpoint missing the branch-hold flag before another
optimizer update. The focused trainer test passed after this resume guard was
added. A subsequent regression also rejects changing the checkpoint's Q15
scale to FP32 on fixture resume.

In `25556f57`, synthetic fixture checkpoints also bind their update settings,
including batch size, accumulation, learning-rate schedule, optimizer, model
configuration and active optimization flags. Trainer regressions reject a
changed learning rate, batch size, total steps or missing contract; the same
settings still reproduce three resumed updates. A fresh run using `--no-resume`
cannot overwrite fixture checkpoints in the same directory. The full focused
CPU suite passed 42 tests, including the 5,000 / 250,000 chat EOS audit above.
This binding is specific to the synthetic fixture and is not a production
launch contract.

In `222f5abf`, mapped fixture accounting uses the compact index's disjoint
windows and exposure counts instead of retaining and rescanning every general
interval. It hashes each synthetic document once when bound. A regression
compares the result with the independent interval ledger across phases; 2,000
draws covering 40,000 targets retain one document metadata record under 250 JSON
bytes. The index still holds per-window exposures and other fixture state remains
in memory. This path relies on one accounting call per indexed draw and saves
the index with the ledger; old interval-ledger fixture checkpoints are rejected.
This is not production replay or source qualification.

In `62a2a399`, extending the compact general index marks its view pending.
The sampler refuses draws, checkpoint creation and checkpoint restoration until
the caller binds a view. A regression starts with an unexhausted old view,
checks those refusals, and verifies deterministic resume after rebinding while
preserving exposure counts. View membership remains the caller's responsibility.

Tensor64 `cc6680a7` adds a separate disk-backed TRAIN chat token store built
from the provisional pinned catalog and tokenizer. It streams complete records,
audits assistant masks and EOS, and permits keyed reads after a store hash check.
Tests compare its tokens to the template and check hash and overlength failures
leave no published store. Tensor64 `ac88b353` adds a separate compact sampler
with phase views, four-exposure caps across phases, unique-label and EOS-block
accounting, and resumable draw state. Synthetic tests compare accounting to
the reference ledger and reproduce draws after a stable-to-decay resume; a
changed earlier phase binding is rejected. In `4ce0aa46`, later phase records
can be appended by publishing a new immutable store. Existing IDs, source IDs
and token payloads must match the old store prefix, and exposure counts and
the pinned store history survive a phase transition and resume. A changed
prefix or a changed existing token record is rejected. Tests also reject
sampling between extension and the next phase binding. In `5f847c59`, snapshots
also bind a canonical hash of each complete catalog record, so changed source
content or metadata is rejected even when its tokens match. They bind the same
DEV manifest across phases; the catalog builder checks exact TRAIN/DEV overlaps
for each phase. This relies on immutable catalogs and stores and does not prove
near-duplicate clearance, rights, admission or source qualification. Older store
schemas are rejected. Phase views remain caller-qualified. In `b04f9324`, the
actual CPU fixture trainer can opt into a pinned compact chat snapshot, with
per-phase manifest records checked against the snapshot and compact state saved
alongside the independent fixture ledger. A changed record or inconsistent
unique-label checkpoint is rejected. The trainer test covers stable-to-decay
resume and a separate 250,000-label compact-sampler audit. In `4e273a01`, a
decay snapshot can append new records at the branch; the trainer test resumes
again during decay and checks identical sampler state and weights. Omitting the
new snapshot is rejected. The bridge still materializes fixture manifests and a
reference ledger in memory, and is not production replay.

In `5f847c59`, the fixture replay stopped silently substituting general
text when the scheduled chat source is exhausted. It now stops, as the prereg
requires, and rejects resuming fixture state that used the substitution. Two
phase-resume tests now provide enough synthetic chat records to avoid exhaustion.

An independent numerical schedule test uses the trainer's WSD function with
22,900 total updates, 100 warmup updates and 15% cooldown. The rate is at the
peak at step 19,465 and decreases on the next step; the QAT boundary helper
switches at zero-based step 19,465. The last scheduled update is one decay
increment above the 0.0002 endpoint, which is reached at the unscheduled step
22,900. This is a calculation test, not a 22,900-update trainer run.

An independent accounting test in `55ee4df6` consumed 5,000,250 distinct
synthetic chat label identities and 5,025,250 total chat labels with repeated
records. These records have distinct IDs but identical synthetic content;
this does not establish source deduplication or admission.
The 5M threshold was reached inside a simulated update and produced a
checkpoint decision at its boundary, with a 250-label overshoot. Restored
ledger and decision state did not retrigger it. At logical step 19,465 the
same helper requested a branch checkpoint and hold, and its QAT decision
changed at zero-based step 19,465. This is an accounting test, not a trainer
run at either production boundary or proof of data admission.

The trainer fixture now reads its general windows through the compact mapped
index, and checkpoints its exposure counts and draw order. The decay manifest
adds a synthetic general document after the branch hold; continuation after a
second interruption still matches the uninterrupted decay run. The separate
250,000-label chat audit uses the compact chat sampler separately. The fixture stages
its pinned sources in a disk-backed catalog and checks exact TRAIN/DEV overlap
before reading records. Tests cover wrong roles, altered source hashes, overlap,
and failure without publishing a catalog. The fixture still materializes its
manifest records, chat records and audit ledger in memory; the catalog is not
an admission or near-duplicate receipt and does not make this a scalable trainer.

In a separate 120-draw-per-phase synthetic mix test, stable consumed 7,168
general and 400 chat valid targets, and decay consumed 5,568 general and 1,650
chat valid targets. Both were within one 64-position window of their planned
95/5 and 77.5/22.5 ratios. Four-exposure caps persisted across phase changes;
record-content changes under an existing identity were rejected. These small
sample ratios are not measured production data.

The fixture is single-process, CPU-only and bounded to 100 updates. It does not
implement production-scale phase transition, actual 5M/19,465 boundary
verification, large-corpus replay, or admission and near-duplicate qualification. The
production G2-B launch guard remains in place; the cloud trainer has no fixture
path. The admitted-document check above does not replace an admitted-chat and
trainer canary once the appropriate phase manifests are available.

## Original DEV stream in the mixed CPU fixture

The mixed CPU trainer fixture can stream general validation directly from the
receipt-pinned P1 DEV manifest and original UTF-8 bytes. It verifies the
receipt and DEV manifest hashes and each consumed byte span, binds the receipt
to the checkpoint, and rejects a changed validation binding on resume. It only
opens DEV for this stream. The original corpus must remain immutable during a
run. The four-document TRAIN fixture and synthetic chat are unchanged; this
is not a production replay, full-corpus validation, admitted-chat canary, or
source qualification. P1 remains UNCLEAN and the production refusal remains.

The actual CPU trainer consumed two original DEV sequences, reporting general
NLL 9.6822; the existing four-update mixed run and three resumed updates still
matched. The test verifies the receipt binding in the checkpoint and refuses a
resume with the original-DEV source removed. See `test_admitted_dev.py` and
`test_admitted_trainer_canary.py` for the byte and integration checks.

## Bounded P2 general replay prototype

P2 admission reports 851,765,788 measured unique TRAIN content tokens, with
topic and source shares still outside the preregistered targets. A new
disk-backed store verifies the P2 receipt, TRAIN manifest, original byte spans,
tokenizer and per-document token counts before exclusive publication. It
retains document and source identities and does not read DEV or EVAL. A compact
general-window sampler reads individual tokenized documents from that store,
applies four-exposure caps and restores its draw state. Inputs and the store
must remain immutable during use.

For a bounded check only, four receipt-verified P2 documents yielded 3,536
content tokens and 54 eligible 64-position windows. Ten draws after a saved
state matched exactly. Twelve focused tests passed, including tampered input,
exclusive publication, exposure exhaustion and changed-phase resume. This
bounded store is `/Volumes/NVM/AI_Agent_Runtime/tmp/t55-p2-four-document-store.sqlite`
(SHA prefix `50858682`); the P2 receipt and TRAIN manifest prefixes are
`1095cbec` and `11bd54e9` respectively.

The actual trainer's bounded stable-phase CPU fixture now accepts that P2
store alongside synthetic chat and original pinned DEV. Four updates had
finite losses and gradients; DEV general NLL was 9.6822. Three resumed
updates matched losses, replay state and weights. A changed P2 or DEV binding
and a ledger/exposure mismatch are rejected on resume. Eleven focused tests
passed after integration. This remains a four-document trainer check, not a
production-scale throughput result. It does not bind source-qualified phases
or approved chat, prove production replay or lift the launch refusal. P2
remains UNCLEAN. The full-store follow-up is recorded below.

## Full P2 store with bounded CPU trainer

The published P2 TRAIN token store contains 789,952 documents and
851,765,788 content tokens. Its SHA-256 prefix is `d2ae56fd`; the full
digest in the build receipt matched an independent calculation. The store is
UNCLEAN and not production-qualified. Its receipt-bound source is described
in the preregistration; it must remain immutable during use.

On the actual CPU trainer, the supplied full store, synthetic chat, and two
original P1 DEV sequences completed four stable-phase updates. Losses were
9.6697, 9.7025, 9.6531, 9.6645; gradient norms were 0.688, 0.567, 0.608,
0.627; DEV general NLL was 9.6827. Three resumed updates matched losses,
sampler state and weights. The fixture counted 832 general targets, 63 chat
targets, 129 masked positions and 3 chat EOS targets. Changed P2/DEV bindings
and a mismatched ledger were rejected. One focused test passed in 776.47 s.

This is a bounded sample from the full store, with synthetic chat; it is not
an admitted-chat EOS audit, full-corpus validation, a production throughput
measurement, or a production replay and schedule test. The original 90 s
canary timed out before its first update while initializing the full replay
index; its failure receipt is preserved. The successful retry used the longer
timeout in `422e65ee`. Receipts and logs are in
`/Volumes/NVM/Tensor64-Private/working/g2b_p2_canary_t55_published_retry/`.
Production G2-B launch remains refused.

The fixture resume path also rejects a checkpoint whose unique-label count
has reached its configured milestone but whose saved milestone flag is absent.
The trainer regression corrupts that flag and confirms refusal before a new
update. This is fixture-only coverage, not an actual 5M-label trainer run.
It also rejects prematurely recorded milestone and branch-hold flags before
the restored count or step reaches the corresponding boundary.

The resumable P2 builder previously skipped comparison of committed token rows
with the pinned inputs when resuming, including after a completed stage. The
builder now re-tokenizes and compares the committed prefix and verifies all
completed-stage metadata before publication. Focused tests reject changed token
bytes, source identity and qualification metadata, while an intact interrupted
stage resumes. The existing published full store was built with the earlier
builder and has not been retrospectively audited by this change; its recorded
digest establishes file identity, not independent token-by-token correctness.

`p2_store_audit.py` provides a read-only full-row provenance check: it verifies
the store, receipt, manifest and tokenizer bindings, retokenizes each TRAIN
record from its checked original bytes, and compares the complete stored row.
It requires immutable inputs throughout and does not open DEV or EVAL. Focused
tests pass for complete and bounded stores and reject a modified token payload
even when the modified store is supplied with its own digest. This adds an audit
path; it does not assert that the previously published full store was audited.
