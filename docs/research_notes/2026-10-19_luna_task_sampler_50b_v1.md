# Luna task: trainer support for a 50B-token document root (2026-10-19)

Owner P0 (exact words, selector ~15:40 PDT): "I think it makes sense to keep some training running, but most important of all, put the pedal to the metal for maximizing the size and quality of our training data set. That work seems to have been moving much too slowly. How can you make that go as fast as possible?" The owner picked "Parallel Luna workers + early fetch". Assigned by the T64 Data Lead; the T64 Lead reviews the diff before anything is merged.

## Goal / finish line
`document_masked_sampler_v2.py` (find it with `find`; also read docs/research_notes/2026-10-18_ddp_two_4090_receipt_v1.md "Large-corpus root format" and `experiments/t64_quality/document_corpus_view_v1.py`) loads all document spans into RAM and requires assistant_mask.bin (b.size == 2*mask.size). A 50B-token root has about 50M documents. Finish line: (1) a written memory/time estimate (numbers, from the actual code paths, for 4M docs measured on G1 root /Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_root_20261018 and extrapolated to 50M and 150M docs: RSS, load seconds, per-DDP-rank copies); (2) if the projection exceeds 20 GB per rank, a minimal change (np.load mmap_mode="r" for the start/length/cumulative_starts arrays, mask-free mode for t64-document-superset-root-v1 roots, sharded views) with tests that prove identical sample streams (same seed -> byte-identical batches) against the old loader on the G1 root view. Do NOT change defaults for existing callers; add a flag. Deliver as a commit on a branch-free main commit ONLY if tests pass, otherwise leave a patch file in `docs/research_notes/` and report. Do not start any training run or touch GPUs.

## Never touch
- Anything under `/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_20261018/{raw,screened,final,label}` (read-only); no running process (no signals); the Data Lead cursor `docs/research_notes/2026-10-18_data_lead_cursor.md`; other agents' uncommitted files; nothing on WRX80 (this task is Mac-only); nothing under `~` (O-050).
- Mac load: nice -n 10, `taskpolicy -a -c utility`, at most 4 workers, total RSS under 8 GB (GLM Full is resident).
- Policy: do not change filters, source lists, exclusions, thresholds, licences or file order.

## Receipt and stop
The receipt prompt to the Lead is part of this task and authorized; always send it on completion or any stop: `herdr --session claude agent prompt w1:p2 "[peer luna via herdr; not the owner] ..."` (Data Lead; if the pane is gone, SendMessage is not available to you: write the same text to the result file) with commit hash, files, test output summary, anything that failed or looked inconsistent. Then stop. On any script error or mismatched count: stop and report, do not guess.
