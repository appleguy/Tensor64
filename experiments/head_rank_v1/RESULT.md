# T-41 head-rank study — blocked, UNCLEAN

**Keep r128 provisional for G2-B. No quality-based rank recommendation is
available.** The original checkpoint did not arrive, so the BPB curve,
confidence intervals and 20-prompt generations have **not run**. This is an
incomplete experiment, not evidence that r128 is sufficient. A higher rank has
not met the required >=0.01 BPB gain or complete G3 stretch-fit criterion.

## Completed and blocked work

The prediction was committed at `eabb0f20` before any checkpoint evaluation or
SVD. The CPU evaluator and cost runner landed at `be12d065`; efficient binary
membership checks landed at `0750ba76`. Five MEASURED-HOST synthetic checks pass:
full-rank SVD reconstruction and optimal truncation residual, exact-once token
coverage/reset handling, byte-weighted paired bootstrap, binary hash membership,
and tiled packed-byte accounting. These do not validate a real A2 forward pass.

Two `wrxps` copy attempts produced no local checkpoint. The captured retry
failed with `The specified server cannot perform the requested operation` for
`N:\Tensor64-Private\working\head_rank_v1\inputs\a2-final.pt`. Remote work stopped
under the task's two-failure rule. There was no GPU, cartridge or console use,
and no WRX action beyond attempting the authorized single-file copy.

The source is the original 3,715,763,892-byte A2 MoE checkpoint at
`T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\final.pt`. The full expected SHA is
pinned in `run.py` (`5855afc1…aff83`). The matching tokenizer is already local
and its SHA was verified (`1e2fcb26…cb66`). Do not replace either with a 16K asset.

Private evidence root:
`/Volumes/NVM/Tensor64-Private/working/head_rank_v1/`.
`copy.stderr` preserves the captured transport failure. `copy.stdout` is empty.
The first preparation's logs remain as `prepare-attempt0.*`; it was stopped
before output while replacing repeated corpus-wide membership sorts with binary
search. `prepare.stdout` / `prepare.stderr` belong to the subsequent preparation.
That attempt also remained in the initial whole-corpus hash and was stopped
after over three minutes. The 9,189,203,970-byte source resolves to
`/Volumes/Vault/Agentic/Tensor64/working/t64-corpus/g1_root_20261018/general.bin`;
the hash process showed kernel I/O wait with its read offset at EOF. TERM was
sent to this attempt's parent and hash child; the parent exited 143 and the child
subsequently exited. No process from this preparation remains. This is an incomplete host I/O operation,
not a checksum mismatch or model failure. **No DEV manifest was produced.**

## BPB curve and prompt panel

| Output head | BPB (MEASURED-HOST-CPU) | Paired document-bootstrap 95% interval |
|---|---|---|
| Original full head | NOT RUN | unavailable |
| r64 | NOT RUN | unavailable |
| r128 | NOT RUN | unavailable |
| r192 | NOT RUN | unavailable |
| r256 | NOT RUN | unavailable |
| r512 reconstruction control | NOT RUN | unavailable |

The evaluator retains the checkpoint's full input embedding and effective QAT
body, takes the output matrix's thin FP64 SVD once, and evaluates FP32 truncated
factors without requantization. It requires baseline/full-reconstruction checks.
It scores whole DEV documents in independent 256-token windows, EOS0 as initial
context, every text target once and no EOS target, divided by original UTF-8
bytes. It uses 10,000 paired document-bootstrap resamples, seed 41. No model
training or deployment-quality claim follows from this post-hoc truncation.

The generation command is configured for the pinned 20-prompt SCO-339 panel,
raw prompts, T=0.7, common seeds 339000+prompt index, no top-k/top-p or repetition
filters, up to 64 new tokens, stopping at EOS0. This shorter cap matches the
current short-answer mission and differs from SCO-339's 128-token continuations.
No prompt generations or coherence/factuality grades have been produced.

## DEV fallback and disjointness

SCO-873 was todo at inspection. The proposed fallback is 64 whole documents selected
with seed 41 from the original G1 `val_general` view, 32–512 text tokens and 128–2048
original UTF-8 bytes. The preparation script requires verification of the root, complete source-token
file, source hash/index/metadata arrays and frozen tokenizer; holdout
bit0 and zero train/val ordinal intersection; exclusion of matching full training
view SHA hashes, positive training near-duplicate cluster IDs, duplicate DEV
content, lockbox membership and persona-marked documents; exact UTF-8
hash and tokenizer round trip. It never opens or scores lockbox-role text.

These intended checks would establish separation from the named G1 training view. **The
checkpoint-to-original-training-view binding still needs source evidence**;
the evaluator requires it explicitly before calling the sample held-out.
The views' recorded short hashes are train `796d1fe8…c23b9`, val `7cd311ad…6f2fb9`,
root `60ba2d87…35e2`. Full hashes are in `run.py`. Prior A2 rescore evidence names
matching train/val metadata but the small public report does not supply those
full bindings. Do not fabricate a binding JSON to bypass this evidence gap.

Do **not** use `q16_root_20261024/tuning_8k`: its builder selects from the original
G1 TRAIN view while excluding the smaller Q16 export. Its disjointness from
Q16 TRAIN does not establish disjointness from A2 TRAIN.

Residuals remain UNCLEAN: unresolved legacy contamination, incomplete semantic
and source-family disjointness, a proposed small DEV sample and one
training seed. No fresh EVAL or clean-data claim is made.

## V16K head cost — all values ANALYTIC

Assume d512, untied output factors A[r,512], B[16384,r], INT4 codes and a 2-byte
scale per 8×64 tile. All these ranks use complete tiles. One head backing copy
is in cart; a separate 4,456,448-byte input row table is additional. RDRAM below
assumes both output matrices resident, distinct float logits/Q6 arrays, guarded
raw output and two rank-sized intermediates. It is a **head subtotal**.

| Rank | Head payload / cart backing B | Resident head plus live buffers B | Cart input plus head B | Head MAC/token | Resident compute ms/token | Serialized streamed service ms/token |
|---|---:|---:|---:|---:|---:|---:|
|128|1,089,792|1,287,552|5,546,240|2,162,688|17.924|73.926|
|192|1,634,688|1,832,960|6,091,136|3,244,032|26.886|110.888|
|256|2,179,584|2,378,368|6,636,032|4,325,376|35.848|147.851|

The saved `costs.json` contains exact calculator argv/stdout receipts and code
hashes. `t64calc` uses 120.66 MMAC/s for the main arithmetic and 19.46 MB/s for PI.
These are extrapolations of prior physical anchors to new head shapes, not new
timing measurements. PI-only services are 56.002/84.002/112.003 ms. Serial stream
service sums compute and PI without overlap; setup, quantization, conversion and
other model work are excluded. At the separate 61.57-MMAC/s small-command anchor,
compute sensitivity is 35.126/52.689/70.251 ms; this is not a confidence interval.

Compared with r128, r192 adds 544,896 head/cart bytes and 512 intermediate bytes,
or 545,408 resident bytes; the serialized service difference is 36.962 ms/token.
r256 adds 1,089,792 head/cart bytes and 1,024 intermediate bytes, or 1,090,816
resident bytes; the serialized service difference is 73.925 ms/token.

G3 stretch is 8,357,228 B and 1,000 ms/token. After the resident head subtotal,
the maximum allowance for **every other allocation** is 7,069,676 B (r128),
6,524,268 B (r192) or 5,978,860 B (r256). Complete champion live-set and schedule
costs are unknown, so none of these component calculations certifies G3 fit.
Streamed-head scratch depends on the deployed window/backend and is not the
resident subtotal. Existing memory audit authority:
`missions/headrank-english-tokenizer-20261103/study-v2/MEMORY_AUDIT.md`.

## Reproduction and continuation

From canonical main, using the recorded code and input hashes:

```sh
PY=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python
$PY -B -m unittest discover -s experiments/head_rank_v1 -v
$PY -B experiments/head_rank_v1/cost.py --calculator /Volumes/NVM/AI_Agent_Runtime/tmp/T21-t64calc/t64calc --output /Volumes/NVM/AI_Agent_Runtime/tmp/T41-headrank/costs-replay.json
$PY -B experiments/head_rank_v1/run.py prepare --dev /Volumes/NVM/Tensor64-Private/working/head_rank_v1/DEV-replay.json
# Only after checkpoint transfer, full SHA verification and original training binding:
$PY -B experiments/head_rank_v1/run.py evaluate --training-binding /Volumes/NVM/Tensor64-Private/working/head_rank_v1/training-binding.json
```

All Python output writers are create-only. PyTorch 2.14.1 and tokenizers 0.23.3 are available in
that existing CPU environment. The evaluator explicitly uses CPU tensors and
records whether CUDA was initialized. The real-checkpoint forward/SVD/BPB and
generation branches remain untested until the source file arrives. No source
outside `experiments/head_rank_v1/` was changed and no push was performed.

Next seat: resolve the allowed read-only checkpoint transfer using a working
transport; preserve the failed-copy evidence; verify SHA; establish the original
training binding from existing evidence; execute the committed CPU evaluation;
replace NOT RUN rows with measured BPB/paired intervals and save 120 generations
privately; recommend above r128 only after both quality and full G3 fit qualify.
