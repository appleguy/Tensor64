# Tensor64 ASCII 16K: large source-group research panels, November 1, 2026

**Status: private source assembly and independent structural audit COMPLETE. Large tokenizer-training/evaluation script PREPARED BUT NOT EXECUTED. No new tokenizer promotion, GPU model run, model-checkpoint mutation, or new GPU lease.**

This continues source-pinned commit `05bc9545`, prior WRX CPU tokenizer experiments `04bef709`, and [Tensor64 Lead SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396). Store only this code and aggregate findings in Git/Paperclip, never the private text, source IDs, token IDs, or model output.

## Authoritative private inputs and receipts

The Mac Pro contains the approved **private-research-only** normalized original sources and can verify their pinned digests. Source dataset labels are: FineWeb-Edu dedup, DCLM-Edu, Cosmopedia v2, FineMath, and Wikipedia English. Their exact pre-existing normalized-content SHA256 pins are embedded in `build_private_panels.py` and checked before accepting a panel. All included source rows have `rights_status=private_research_only_release_unreviewed`, which is **NOT a license/rights clearance for student/model training or publication**.

The original 713 strict-ASCII corpus is read-only and still contains only `text`, `source_role`, and `diagnostic_split`. The original 1,920-row parent `common_train.jsonl` retains source_index and fineweb_row. A SHA-verified, hash-based 1:1 join recovered **713/713** distinct original document identities, with no ambiguous matches. Parent SHA256 `6f9d451dc0878df256b11d0df28664bed18b50800f8f7cedb9c03db6a09ba409`, derived SHA256 `d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00`. FineWeb row identity does **not** establish its publisher-domain lineage.

`build_private_panels.py` ran successfully on the Mac Pro in **20.99 seconds** using the existing acquisition virtualenv; private research-only results were written create-only beneath:

`/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lineage_ascii_v2/`

| Versioned frozen panel | Excerpts | ASCII bytes | Distinct source groups | SHA256 |
| --- | ---: | ---: | ---: | --- |
| design | 22,830 | 22,929,287 | 15,762 | `4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26` |
| webdomain_diagnostic | 1,670 | 1,660,284 | 1,034 | `25e58e3c92b94640917f9b3a0260dee46a1d1a1e090523171b27f328c6df0b41` |
| wikipedia_diagnostic | 2,500 | 2,496,342 | 2,500 | `b9031e1a516669604fccbef4479d491b55b4bdb13f1eff8480898d8d0f2ee377` |

**Panel manifest exact SHA256:** `b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831`.

An independent, separately written `audit_private_panels.py` executed on the private files and returned `PANELS_AUDIT_OK`. It verified all hashes, exact-length constraints, 512–1024 original ASCII text bytes per excerpt, exact-text uniqueness, source-role tags, per-panel source groups, and zero cross-role group IDs. No raw document text or per-document IDs were returned.

**What disjoint means here:** FineWeb/DCLM website domains are hashed before role assignment and blocked across design/diagnostic. Wikipedia is a separate publisher/source family, excluded from tokenizer training; its page groups are not in the design split. This is a structural source-family distinction, NOT global semantic or all-turn near-duplicate certification. The bounded 4-band SimHash screen reported zero within-threshold near matches after quarantine, but it intentionally skips extremely common buckets, so do not claim full near-duplicate clearance or a sealed lockbox.

## WRX hardware and existing tokenizer evidence

WRX80 is the preferred actual experimental/training host. The previous **WRX CPU** 713-document run produced four teacher-pruned ASCII 16K tokenizers and a tiny-corpus BPE. All prunes lost to frozen Ultra; the small BPE gained on design and lost on diagnostic. Those prior results stand and are not modified.

At the live hardware snapshot during this task, **GPU0 RTX4090** had an active DeepSeek workload (despite an out-of-date `free` lease); **GPU1 RTX4090** was physically idle and lease free; **GPU2 RTX3090** had become physically idle after its earlier Hy-Memory use. Fresh CAS lease plus actual process, PAUSE, WHEA, temperature, power, headroom and supervisor checks remain mandatory before any GPU launch. The one-physical-GPU-per-model rule remains absolute. No GPU launch was justified by the findings here.

WRX raw parquet sources are cached and SHA pinned, but the current CPU Python environment lacks a Parquet reader. Its existing compiled English/facts 8K token-stream document spans have `start`, `end`, `sha256` and token counts but **no original source-group names**; a bounded WRX audit confirmed this on 25,000 records from each stream. Thus decoding those streams cannot independently establish the desired publisher/source-family-disjoint comparison.

An authenticated Mac-to-WRX transfer of the small aggregate manifest succeeded and was hash-verified on WRX, but attempts to transfer the private research text panel files were blocked by tool safety controls. Do not bypass those controls or claim the raw panels exist on WRX. The full candidate evaluator is therefore prepared for the Mac private source environment, not yet run; the actual new BPE candidate hash, compression, C_s and bootstrap results are **not available**.

## Next authorized experiment, predeclared

`large_bpe_eval.py` (syntax compiled, **not run**) proposes two new untrained 16K tokenizers, and compares them against **the exact frozen Ultra tokenizer** and original source-pinned Nemotron, LFM2.5, Qwen/Groot teacher tokenizers. Source SHA pins were checked against the original Mac files:

- Frozen Ultra `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`
- Nemotron `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`
- LFM2.5 posttrained `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41`
- Qwen3.6/Groot ordinary `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`

Both proposals use 16,384 IDs, EOS0, PAD1, 256 ByteLevel base bytes, 16,126 strictly ASCII learned merges, Unicode byte-lossless fixture checks, source SHA pins and readback verification. Candidate A trains on the full research design corpus with HF ByteLevel pretokenization; Candidate B uses LFM2.5's source pretokenizer with the same design corpus. Frozen Ultra remains unchanged. The controls/teachers are only for CPU tokenizer metrics, not actual teacher model likelihood or KD. Compare native **byte** boundaries C_s/C_t, exact token occurrence O_t, vocabulary overlap, bytes/student token, teacher/student token ratio, source groups and paired document bootstraps. A higher C_s is not probability-mass coverage.

The `large_bpe_eval.py` code has the following frozen preselection gate for **each** independent diagnostic partition: compression relative to Ultra >=1.0 and teacher C_s no more than 1 percentage point worse for each of Nemotron, LFM2.5 and Qwen/Groot. Every candidate must pass strict Unicode losslessness and EOS/PAD invariants. Passing structural gates alone still **cannot** permit student GPU training until rights/source qualification, genuine semantic disjointness and a preregistered equal-budget CE-only/KD test are available. The J4 CE/KD gate failed, and SCO-339 remains blocked by SCO-340 parity. No new student head should be trained or promoted automatically.

## Operator and retention

The actual prepped, pinned source and frozen panels are left untouched on the Mac. Re-run only through a fresh versioned output directory, never overwrite old studies. Preserve all data and candidate artifacts at least through **November 30, 2026**. In Paperclip, SCO-396 integrates and SCO-301 owns teacher qualification; do not create a duplicate issue or wake a model merely for telemetry. Report a new factual receipt only after a real result exists.

**Required correction/next step:** A supported access path that allows the authorized local tokenizer CPU evaluator to read the private panel and write its own write-once results, or a properly authorized on-host Paperclip run, is necessary for large BPE training/evaluation. Do not work around a blocked tool action by silently moving private text to an uncontrolled share. Do not treat the prepared script as an executed experiment.
