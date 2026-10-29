# SCO-140 distillation-first pilot preregistration

ANALYTIC / UNCLEAN. Frozen before any student quality result. Owner authorization
of 2026-10-29 applies; fresh resource admission is the only GPU approval gate.
The recipe is `sco140_kd_seed1996_recipe_v1.json`; its adjacent SHA-256 file binds
these choices. Training has not started. This is a single-seed pilot, not a
powered confirmation or a clean-data result.

The primary contrast is LFM2.5-8B-A1B-Base KD minus CE-only, seed 1996, at
200,015,872 student positions. Negative shared-byte BPB favors KD. Both arms use
the frozen Lightning Global-mass 16K tokenizer (`b6f63c50...`), Arch A MoE +
Engram v2 with rank-128 untied head, identical random initializer, train role,
sequential replay, AdamW, LR and QAT schedule, and the same admitted runtime.
The original CE manifest SHA is
`55baf3f75051f130d84a152a23254fa219fbe759117e9aed25300a85734228e3`.
The matched CE overlay records the updated common trainer source without editing
the historical manifest. A previously launched CE on different source must have
that difference disclosed; do not silently describe it as an exact source match.

The KD objective averages `(1-lambda*m)*CE + lambda*m*KD` over all labelled
positions, with the existing 0.01 auxiliary loss unchanged. KD is teacher cross
entropy on projected top-32 IDs plus a residual tail bucket, at temperature 1.
It differs from forward KL by the teacher entropy constant; do not report the
logged KD cross entropy as a full-vocabulary KL. The tail student log mass is
computed by logsumexp outside top-k. This pilot uses the writer's existing k=32;
it does not silently claim the draft v3 top-64 fidelity hypothesis was tested.

Lambda follows global step / 1525: 0 to 0.5 over the first 10%, hold through
90%, then return to zero. A valid target requires the shared-boundary and
conditioning checks from SCO-139, a complete verified chunk, projectable mass
at least 0.001, and a labelled student position. Projectable mass is provenance,
not an extra loss weight. EOS is retained if valid; padding/ignored labels are
never targets. No lockbox role is trained on or scored.

Freeze the production chunks available immediately before launch into one
immutable target manifest. Use every existing valid position and CE elsewhere,
including wholly uncovered microbatches. Report attempted positions, stored
rows, valid labelled exposures, coverage by step, all drop reasons, and the
realized lambda-weighted exposure. At least one valid target must occur at a
nonzero lambda; a zero-dose run is a CE diagnostic. Do not append newly completed
shards to an active run. More coverage creates a new manifest and new run.
Partial coverage, boundary alignment, low projectable mass and tail fidelity
are distinct quantities and must be reported separately.

The frozen evaluation membership is the promoted Stage B confirmation role,
2,499 documents, receipt SHA
`ffa41bb9977d9719b8159999774c351b957a998361623bd0e8680839e2ba160d`.
Use original UTF-8 source bytes, not NFC-normalized receipt copies. The headline
is pooled bits divided by pooled bytes on the historical unflagged panel; report
the full panel beside it. The fixed sidecar is
`docs/research_notes/2026-10-25_stage_b_containment_flags_v1.csv`, SHA
`f98545b19a9f18cd6a34826908337cbe8bb2003f6bbac6ff5c284761f9eaa933`.
Its existing `matched >= 80` rule flags 79 documents and leaves 2,420. Do not
choose exclusions after seeing scores. That historical scan is against
g4a_final, not a completed exact-current-train audit: retain this residual in the
headline. Source-ID-to-receipt mapping must be verified before scoring; no panel
scores were computed by this task. A later exact-train scan is reported as a
separate sensitivity with its own hash, preserving this preregistered headline.

Use `shared_byte_bpb.Policy(reset="shared_bytes", boundary="grapheme",
max_bytes=256, oversize="error", retokenization="score_reset",
max_target_tokens=256)`. Plan identical spans from the common tokenizer before
reading logits. Reset state and use the same BOS policy for both arms; compute
full-vocabulary causal target-token NLL. The 256-byte window is deliberately
conservative relative to the 256-token context. Retokenization drift is reported
and scored on the reset bytes; an oversize/context error fails scoring rather
than dropping documents. These shared-reset scores are not the old Q16 endpoint
or a full-context likelihood claim. Score final checkpoints once for this pilot;
intermediate train validation is diagnostic and never chooses the checkpoint.

One primary contrast is registered. Report its effect and per-document paired
uncertainty, explicitly conditional on one training seed. Do not make a
seed-population significance or adoption claim. The existing synthetic power
tables are not measured power. Any later confirmation retains the v3 plan to
measure CE seed variation, freeze the practical margin and 5/8-seed rule before
KD outcomes, and use one contrast. This pilot does not authorize additional
confirmatory looks or infer equality from a small difference.

`sco140_queued_kd_arms_v1.json` contains manifests only for seed 1997 (with its
own matched CE partner and replay), a 24B teacher comparison, Engram-specific KD,
and constant lambda 0.45. Constant lambda and 8B-versus-24B are descriptive.
For teacher-size comparisons use identical positions/intersection masks and
report both realized doses. The Engram ablation routes the KD-minus-CE gradient
correction only into Engram tables while CE/aux still train all parameters;
this needs a separate implementation and gradient-isolation tests. None of
these queue manifests launches a job.

Student cost is ANALYTIC sensitivity: at assumed 6/12/24 seconds per update,
1,526 updates require 2.54/5.09/10.17 GPU-hours, excluding teacher generation,
evaluation, compilation, validation and checkpoint I/O. These are assumptions,
not an ETA. Report first-step time separately from steady updates and derive ETA
from the admitted run. Teacher cost is attempted positions divided by measured
attempted positions/second; cache costs are paid once per teacher/replay and
reused by appropriate arms. The 24B runtime/precision is not yet qualified.

Checkpoint every 15 minutes, retain two latest generations, honor PAUSE_ALL and
resume the same command. The checkpoint binds the target manifest hash and next
draw, including shard hash/offset. A changed manifest, tokenizer or cursor fails
resume. The unit tests establish exact CPU synthetic pause/resume, not CUDA
bitwise reproducibility or a Windows shutdown/restart path.

Before launch, record a fresh read-only WRX admission with timestamp and hash,
free Tensor64 4090 lease, queue/conflict state, unchanged GPU policy, WHEA/driver
reset status, pause-file state and the 20 GiB E: reserve. Record the admitted
GPU UUID/runtime and concrete target manifest hash in a separate immutable
launch receipt. Preserve GPU2/3090 and GLM; change no clocks, drivers, host
lifecycle, console, firmware, voltage or power. Initiate nothing at or after
2026-10-29 18:00Z. No new receipt/privacy/Lead approval is required.

Residuals accompany every result: legacy 178 train + 4 validation crosswalk gaps;
297 train + 2 selection candidates excluded without complete independent
disposition; semantic/source-family, MinHash and SFT all-turn checks incomplete;
historical Stage B sidecar not an exact-current-train audit; duplicated domain
validation arrays; teacher-runtime/conditioning/fidelity qualification pending;
packed arithmetic and physical fit unproven. HOST tests and ANALYTIC plans show
neither model quality nor EMU/SIM/PHYS performance.


## 2026-10-29 CE-source equivalence and common runtime addendum

HOST / UNCLEAN; no independent review. This append-only addendum answers Lead
comment `9dcaed67-3d5d-4daa-bcf6-9ca7ff7ccfb6`. The preceding preregistration
had SHA-256 `6c70f5c544b4ea37d044b6472298ca463118a640cafe013b3a5235dbe1f248c9`;
its choices and immutable recipe bytes are unchanged. Full receipts are in
`sco140_ce_equivalence_receipt_v1.json` and the issue report/artifact bundle.

Exported byte-for-byte with `git show 6813b0d8:experiments/t64_quality/train_t64cs.py`
and `git show 1d55152e:experiments/t64_quality/train_t64cs.py`, SHA-256 respectively
`ce6a78679a129d4a14f8fb6a542758561c32daf8d365936ac0b876c01fb34b98` and
`e6fed3148177ea294207731709c812e08c5a56a662f5084928587fab1768b4fe`.
The old trainer was never taken from the working copy. Both use seed1996,
tokenizer b6f63c50..., unchanged train-role replay and 32x256x16 batches, with
three updates of the original 1526-update WSD/QAT schedule. Thus QAT remains
off throughout this prefix; this is not QAT-phase or full-trajectory parity.
All replay arrays and the 16 recipe source pins were checked before runs.

| HOST check | Old CE losses, updates 1/2/3 | New CE losses, updates 1/2/3 | Result |
|---|---|---|---|
| CPU d16 fixture, real replay/tokenizer | 9.7064 / 9.7081 / 9.7083 | 9.7064 / 9.7081 / 9.7083 | All 48 raw microbatch losses and model/AdamW/RNG/sampler digests identical |
| WRX full Arch A, eager | 9.7058 / 9.6462 / 9.6116 | 9.7058 / 9.6462 / 9.6116 | Printed CE/aux/LR/grad-norm identical at all 3 updates |

WRX raw microbatch CE differs by at most `1.33514404296875e-5`; RNG and sampler
digests match, model and AdamW digests do not. The preserved strict bitwise
checker returns exit1 / `pass=false`; it is not relabelled as a bitwise pass.
The pre-existing Lead printed-loss criterion passes. Cause of the small GPU
drift was not isolated; shared model `index_add_` reductions make nondeterminism
a plausible inference, not a demonstrated diagnosis. No second CE control is
needed solely because of these two trainer versions under the accepted criterion.
The Lead explicitly accepted the CPU source-equivalence result and made the WRX
prefix optional (comment `303254f0-58a4-4e73-ac41-ea7f5450a7e8`).

The pinned compiled first forward failed with `torch._inductor.exc.TritonMissing`
in Python3.12.9 / torch2.11.0+cu128. Per that Lead direction, BOTH full arms must
record this common runtime override in their separate launch receipts:
`compile off: Triton unavailable in the pinned runtime; eager rate measured at
29,443 positions/s on GPU0 in the earlier step test (HOST)`.
That historical rate is not this diagnostic's throughput. No Triton/environment
change was made. Keep data, roles, seed, schedule, QAT and checkpoint policies.

Diagnostic observations only: log each update, observe each CE scalar, skip
validation, hash checkpoint tensors instead of writing them, and use the existing
pause path after update3. An empty unused `train_persona.bin` avoids a shared
startup TypeError from default persona mix plus `_LightTokenizer`; replay never
reads the placeholder. The frozen CLI otherwise retains its values.

The optional WRX smoke also found **23.86 decimal GB peak allocation from
update2 in BOTH versions**, about 22754.67 MiB versus the 21504 MiB envelope. The
first-update 16.38 GB peak does not establish multi-step fit. A pause was requested
at 09:27:06Z; both workers had already begun and completed 3 updates. An earlier
claim that the second worker was blocked was corrected. Canonical GPU0 lease
released 09:27:13.72Z; post-run GPU0 was 0%/23 MiB. No further GPU diagnostic ran.
Training/runtime owners must handle the observed envelope before long-run fit
can be claimed. The final diagnostic runner now bounds future CUDA allocator
usage and requires a single admitted 4090 UUID; that added guard is CPU-checked,
not GPU-validated. The exact executed WRX runner remains archived separately.

All prior UNCLEAN residuals remain, including 178 train/4 validation crosswalk gaps,
297 train/2 selection candidates excluded without independent disposition,
incomplete semantic/source-family/MinHash/SFT scans and historical Stage B flags.
No lockbox was trained on or scored. These are training-loss checks, not model
quality, independent review, packed arithmetic, EMU/SIM/PHYS or N64-fit evidence.


## 2026-10-29 memory-direction and runtime handoff addendum

HOST / ANALYTIC / UNCLEAN. The Lead decision on SCO-167, comment
`d720c1f3-a69a-4dc7-8a45-29387ad3a254`, supersedes the historical
21,504 MiB diagnostic envelope; it is not a frozen recipe cap. The source
comparison runner now has no default allocator limit. An explicitly supplied
`--max-gpu-memory-mib` remains an optional diagnostic setting. Historical
receipts, executed-run hashes and the failed strict CUDA comparison remain
unchanged; this correction does not rerun or reinterpret them.

SCO-167 owns the quantization-aware-training (QAT) memory smoke and common
geometry choice. Both production arms remain eager. B32/S256/accum16 is the
first choice under the Lead's reserved-memory rule. If that smoke selects
B16/S256/accum32, both arms must use it with immutable replay reblocking and
sparse-target coordinate remapping, fresh hashes and a same-window-per-update
proof; changing flags alone fails the pinned sampler/cache shape checks.
The fallback mapping is `new_micro=2*old_micro+old_b//16`,
`new_b=old_b%16`, with token position unchanged. This preserves 131,072
positions per update, but does not establish bitwise floating-point equivalence.

Qualified teacher targets are available per SCO-139's qualification receipt
SHA-256 `18f3a8d7d5fe4e3d6d6030469303a188b007d3727a43d062e2b76c9a760ec409`.
SCO-165 owns final all-available qualified snapshot freezing, any selected
fallback target remap, fresh resource admission, canonical free-4090 lease,
launch and first checkpoint. CE-first ordering and no GPU0 time-sharing remain.
No source-worker GPU job, QAT fit, student quality or physical-console result
is established by this addendum. All prior UNCLEAN residuals and lockbox
exclusion remain; the frozen recipe and trainer bytes are unchanged.
