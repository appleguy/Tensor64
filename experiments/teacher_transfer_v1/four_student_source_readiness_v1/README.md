# Tensor64 four-student source readiness, executed CPU audit

Date: 2026-11-02. Existing Mission f40a7b19-c5de-42db-b44f-091e60b48e08, existing Lead issue SCO-396. Lane M, Models & Quality.

**Disposition: BLOCKED_NOT_TRAINING_CLEARED.** All four newly optimized ASCII16K tokenizers are verified research artifacts. They are not yet trained student language models; Frozen Ultra remains a historical comparison and optional input-embedding donor only.

## Reproduction and evidence

From this directory:

- python3 -m unittest discover -s . -p test_audit.py -q
- python3 audit.py --output RESULTS.json

Executed 2026-11-02: 10/10 synthetic unit checks passed. The live CPU read-only audit independently SHA-256 checked each of the four private selected tokenizer JSONs against the authoritative registry, plus all four original historical source-role receipt files against the Q16 materialization manifest. The resulting aggregate-only RESULTS.json SHA-256 is **4a86f99ac437b7984daba8110a1d96c6b3ec210bbfc91770b02218e93ad2ab4a**. The explicit result is **BLOCKED_NOT_TRAINING_CLEARED**. The script exits zero when the audit finishes, not when training is approved. No GPU, teacher, checkpoint, lease, or paid inference was used.

## Source readiness by existing dataset

| Existing source/role | Verified status | New-student TRAIN disposition |
| --- | --- | --- |
| Historical Q16 role receipts | 218,963 filtered TRAIN documents; 499 Stage A selection, 2,499 Stage B confirmation candidates, 748 locked evaluation items. Four original receipt file SHA-256 pins match. | Not clean-qualified for the four new tokenizers. Its existing shards and role receipts are bound to historical b6f63c50... tokenizer IDs; re-encode the *same qualified original source bytes*, not old IDs. |
| Historical Q16 exclusion and leakage | 297 current train candidates and 2 older Q16 selection candidates excluded. General-root 178 train and 4 validation prompt hits not yet crosswalked. Exact/hash checks do not prove semantic or publisher-family disjointness. | Review additional contamination, rights, lineage and all-turn source membership. Earlier owner acceptance of residual risk for private Lightning research did not certify a fresh four-teacher comparison. |
| 27K private tokenizer research corpus | Research-design subset 22,830, split as 20,499 design training and 2,331 design tuning; diagnostic web/Wikipedia panels were viewed repeatedly across method development. Tag private_research_only_release_unreviewed. | Explicitly NOT student model-weight TRAIN data without separate source-role/rights clearance. Already viewed panels are not a new lockbox. |
| Original LFM C1 scoring panel | 660 scored positions and related source posterior controls; owner now parks LFM2.5. | Scoring only, never silently promoted into student TRAIN. |
| Old Stage A/B and locked factual/freeform fixtures | Historical control and prior-evaluation evidence, some previously viewed. | Evaluation/reference only. Need fresh publisher/source-family and semantic-disjoint selection, confirmation and sealed lockbox before a confirmatory result. |

The historic Q16 export manifest pins token shards, membership, exclusions and the old tokenizer; it does NOT provide independently reviewed per-item rights, publisher/source lineage, semantic clusters, and all-turn contamination attestations. The previous exact-hash role checker labels its result PASS_ENUMERATED_HASH_RULES_ONLY, never full clearance.

## Optional private source-role index screening

The auditor can consume a separate private JSONL index with --private-index /ABSOLUTE/PRIVATE/path.jsonl. Each row must have exactly these fields:

- doc_hmac: keyed opaque document identity, lowercase SHA-256 hex
- content_sha256: raw-source-content hash, kept in private input only
- source_family_hmac: consistent publisher/host/source-lineage group *across* roles
- semantic_cluster_hmac: independently assigned semantic/near-duplicate group across roles
- role: train, selection, confirmation, or lockbox
- rights_scope: private_train_approved for train; private_evaluation_approved for other roles
- rights_evidence_sha256: pinned external rights-review evidence

The code rejects duplicate identities/content across or within roles, publisher and semantic cluster overlap across roles, invalid rights scopes, missing roles and malformed records. It returns only aggregate counts, safe hashes, and violation counts. Do not put the private input into Git or Paperclip. A structural pass does not certify that supplied source IDs, rights labels, or semantic groups were truthfully/independently verified. A separate data rights and contamination review plus a fresh frozen evaluation manifest remains essential.

## Minimal preregistered path toward learning evidence

1. Data Lead provides source-family/semantic and all-turn contamination checks, exact per-document provenance and rights/scope evidence. Construct truly fresh source-family and semantic-disjoint roles, review overlap against older Stage A/B and locked fixtures, and seal the independent confirmation/lockbox before model selection.
2. Training owner re-encodes a single authorized text membership **separately four times**, with Nemotron e9557e6a..., Groot 8c24ad57..., Qwen 52f9e8fd..., and Ling 00ae7fd3... selected SHA-pinned ASCII16K tokenizers. Verify exact source-byte roundtrip, EOS0/PAD1, all 256 byte bases, exactly 16,126 learned raw-ASCII merges, and IDs 0..16383. Write four independent private manifests, not legacy Ultra token shards.
3. Train four separately initialized student input embeddings and output heads with the same body, optimizer, QAT implementation, eligible source replay and appropriate equal-budget comparison. Optional Ultra **input** embeddings may donate byte-matching rows, but an old Ultra trained output head must NEVER be relabeled as new IDs. Fix independent seeds and matched raw-byte exposure plus a separately reported FLOP-matched view; tokenizer lengths vary, so raw bytes, student positions and FLOPs are separate quantities.
4. Compare matched CE-only controls first. Only later add KD from source-qualified, separately admitted, fully single-GPU-resident nonthinking original teachers, with actual full native head scoring, native residual and answer-stop semantics, normalized full-vocabulary mass, and explicitly bounded multi-token continuation error. First-hop native ID maps are not exact arbitrary student-token probabilities.
5. Primary: independent held-out **bits per original raw byte**, paired by source document/seed. Secondary: blind question-answer correctness, coherence, EOS/repetition, actual VRAM and student memory, head/ROM ABI and measured physical N64 committed tokens/s. Prior J4 two-seed mean KD minus CE was -0.0040046 BPB, failing its preregistered -0.005 acceptance gate; do not reframe this as a success.

## Next action, ownership, preservation

**Next reversible step:** Data Lead delivers new private reviewed rights/lineage/semantic source-role index and fresh evaluation-role manifests. Training owner then builds four separately re-encoded, hashed data and initializer manifests. Only afterward can existing SCO-396/SCO-414 ownership and GPU admission consider a bounded CE-only learning pilot. No new standing teacher inference reservation, Mission, Lead, quota retry, offload, or paid service is authorized.

Keep original write-once private experiment outputs through at least November 30, 2026. This directory contains only source code, synthetic tests, public-safe aggregate receipt and a decision note. Rollback means reverting/removing only this new directory; never reset, stash, rewrite or remove unrelated working-tree changes or private artifacts.
