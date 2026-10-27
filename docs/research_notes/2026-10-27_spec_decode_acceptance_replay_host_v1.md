<!-- Luna Max desk study output (native-multi-position-study@t64), copied UNMODIFIED below this banner 2026-10-27; ANALYTIC / HOST proposals until the reviewer lane and t64-codesign verify. -->

# CPU speculative acceptance replay — RESULT2

## Finding

**Evidence class: HOST.** On the fixed Stage A sample, prompt-lookup unigram proposals had the highest average accepted prefix: at `n=1, k=8`, 465 accepted draft tokens over 1,605 replay verify steps, or 0.290 accepted tokens per step. The sequence replay advanced 1.276 target tokens per step after counting the accepted prefix plus one target correction/bonus token where available. This is acceptance behavior only; it does not measure batched target verification or establish a speedup.

At `k=8`, the trigram proposal was more selective but much sparser: 219 accepted tokens over 1,842 steps (0.119 per step), versus 334/1,730 (0.193) for bigrams and 465/1,605 (0.290) for unigrams. For the best case, the first proposal position matched on 211 of 936 reached positions (22.5%); the depth-eight result was 10/10, a very small conditional sample. The separate-drafter route therefore has a measurable prompt-lookup baseline, but this run does not support treating an n-gram drafter as a strong Tensor64 drafter.

The optional tiny trained drafter was not run. The local `q16_tiny_sealed_checkpoint.pt` is documented as a 64-token-vocabulary, 64-dimensional, two-layer scoring fixture, so it is not compatible with Dory’s tokenizer or a useful trained draft. The task supplied no separate draft-training corpus; training on Stage A would compromise the held-out evaluation. A compatible trained draft needs a disjoint local training source and target-compatible vocabulary.

## Method and provenance

- **HOST target:** NVIDIA Nemotron-Labs Dory 1.0 4B MXFP8 reference; PyTorch CPU BF16; MXFP8 weights exact-dequantized to BF16 by reference loader; `loops=2`, CPU, 4 PyTorch threads, process nice 10. PyTorch `2.16.0.dev20261022` on `macOS-27.0.1-arm64-arm-64bit-Mach-O`. The reference’s weight dequantization and greedy generation are in `experiments/dory_ref/dory_ref.py:36-40,197-207`.
- **HOST target run:** 64 windows × 32 fixed greedy tokens = 2,048 target tokens. Target generation took 1,658.743 seconds, or 1.2347 tokens/s including each prompt prefill. Model load: 1.502 seconds; a prior smoke run had read the weights, so treat this as a potentially warm-cache load rather than a cold-load measurement. These are Mac CPU measurements only.
- **HOST inputs:** 499 Stage A documents (2,588,362 UTF-8 bytes); a reproducible domain-stratified sample of 64 distinct documents, one first 1024-byte UTF-8-safe window per document, 32 target tokens per window. Prompt length averaged 236.672 tokens including BOS. Selected domains: books 19, qa 7, recent encyclopedic 14, science 13, web-edu 11.
- Sample selection: domain-stratified proportional to manifest raw bytes; within domain, SHA256(doc_id) ascending. Selected document-set digest: `29f990d5accd520ae937cb9361b60f02cfd4c2ae30f39412044d7c32816c6db2`. Stage A `docs.jsonl` SHA-256: `f1d3e7f44ba935f26562b3f83ed1824c9f97ab534f5acad0f024226d23296e94`; manifest SHA-256: `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee`. No prompt or generated text is included here or in the committed harness.
- **HOST model provenance:** model-file checksum recorded in its sidecar: `2dd3ff9600a62b0006c166a45a1c8e33e5f77aafc7e6929a21f3d7bc852e2c8e` (not rehashed by this harness run); tokenizer SHA-256: `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`.
- Drafts: suffix n-gram sizes `n=1,2,3`; proposal widths `k=2,4,8`. Each replay starts from the prompt plus target tokens already emitted. It stops counting accepted positions at the first mismatch, emits the next target token as correction/bonus, and repeats against the fixed greedy target trace. All nine configurations conserve the 2,048 target tokens.
- The report records the first 1,024-byte window only for each selected document, not every possible window in all 499 documents. Stage A here is general text; there is no chat-versus-general split.

## Overall replay results

All values in this table are **HOST replay measurements**. `accepted / verify` is the mean accepted draft prefix length. `target fallback tokens` includes correction/bonus tokens and target-only progress when the draft proposes nothing or accepts no token. `sequence tokens / verify` adds accepted-prefix and target fallback tokens in the replay; it is not a throughput claim. `accepted / all proposal slots` includes proposals after the first mismatch, which cannot extend the accepted prefix.

| n | k | verify steps | proposed tokens | accepted tokens | target fallback tokens | accepted / verify | sequence tokens / verify | accepted / all proposal slots | lookup ms / verify |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1,680 | 1,980 | 387 | 1,661 | 0.230 | 1.219 | 19.5% | 0.0081 |
| 1 | 4 | 1,626 | 3,591 | 440 | 1,608 | 0.271 | 1.260 | 12.3% | 0.0081 |
| 1 | 8 | 1,605 | 6,385 | 465 | 1,583 | 0.290 | 1.276 | 7.3% | 0.0082 |
| 2 | 2 | 1,783 | 744 | 278 | 1,770 | 0.156 | 1.149 | 37.4% | 0.0132 |
| 2 | 4 | 1,746 | 1,295 | 317 | 1,731 | 0.182 | 1.173 | 24.5% | 0.0133 |
| 2 | 8 | 1,730 | 2,225 | 334 | 1,714 | 0.193 | 1.184 | 15.0% | 0.0135 |
| 3 | 2 | 1,880 | 364 | 176 | 1,872 | 0.094 | 1.089 | 48.4% | 0.0158 |
| 3 | 4 | 1,852 | 588 | 208 | 1,840 | 0.112 | 1.106 | 35.4% | 0.0158 |
| 3 | 8 | 1,842 | 988 | 219 | 1,829 | 0.119 | 1.112 | 22.2% | 0.0158 |

The n-gram has no neural layers or neural MACs; lookup time above is the measured host CPU time around the Python proposal call. It is not a draft-to-target MAC ratio and is not transferable to N64 cycles.

## Acceptance by proposal position

Each cell is **HOST accepted/reached (conditional rate)**. “Reached” means the position was compared after all earlier proposal positions in that verify step matched; positions after the first mismatch are not reached. `Proposal slots` can be larger because the draft emits the full block before verification. Deep-position rates have small denominators.

### k=2

| n | position 1 | position 2 |
| ---: | ---: | ---: |
| 1 | 258/1,011 (25.5%) | 129/242 (53.3%) |
| 2 | 177/382 (46.3%) | 101/168 (60.1%) |
| 3 | 108/185 (58.4%) | 68/104 (65.4%) |

### k=4

| n | position 1 | position 2 | position 3 | position 4 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 223/957 (23.3%) | 107/212 (50.5%) | 69/102 (67.6%) | 41/69 (59.4%) |
| 2 | 145/345 (42.0%) | 81/140 (57.9%) | 53/79 (67.1%) | 38/51 (74.5%) |
| 3 | 86/157 (54.8%) | 57/84 (67.9%) | 40/55 (72.7%) | 25/33 (75.8%) |

### k=8

| n | position 1 | position 2 | position 3 | position 4 | position 5 | position 6 | position 7 | position 8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 211/936 (22.5%) | 99/201 (49.3%) | 60/95 (63.2%) | 35/59 (59.3%) | 23/32 (71.9%) | 15/20 (75.0%) | 12/14 (85.7%) | 10/10 (100.0%) |
| 2 | 134/329 (40.7%) | 70/130 (53.8%) | 44/67 (65.7%) | 30/43 (69.8%) | 19/25 (76.0%) | 14/18 (77.8%) | 12/12 (100.0%) | 11/12 (91.7%) |
| 3 | 75/147 (51.0%) | 46/72 (63.9%) | 32/44 (72.7%) | 20/27 (74.1%) | 14/19 (73.7%) | 12/12 (100.0%) | 11/12 (91.7%) | 9/11 (81.8%) |

### Accepted-prefix length histogram at k=8

HOST verify-step counts by the number of contiguous draft tokens accepted:

| n | 0 accepted | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | verify steps |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,394 | 112 | 39 | 25 | 12 | 8 | 3 | 2 | 10 | 1,605 |
| 2 | 1,596 | 64 | 26 | 14 | 11 | 5 | 2 | 1 | 11 | 1,730 |
| 3 | 1,767 | 29 | 14 | 12 | 6 | 2 | 1 | 2 | 9 | 1,842 |

The depth-eight conditional rate for `n=1` is 10/10, but only ten steps reached that position. The corresponding counts for `n=2` and `n=3` are 11/12 and 9/11. These are sparse tails, not reliable estimates of broad acceptance.

## Domain slice and route scope

The following **HOST** domain slice is for the strongest overall case (`n=1, k=8`); it is descriptive and uses small per-domain samples.

| Stage A domain | windows | accepted tokens / verify step |
|---|---:|---:|
| books | 19 | 0.242 |
| qa | 7 | 0.247 |
| recent encyclopedic | 14 | 0.402 |
| science | 13 | 0.359 |
| web-edu | 11 | 0.199 |

This result covers the rank-2 resident-drafter route’s prompt-lookup component. It does not test an MTP head, a trained neural drafter, recurrent-block reuse, or diffusion: those routes need their own proposal/target interface. It also does not execute a batched `k`-position target verifier, measure state rollback, or predict RDRAM fit, N64 latency, or tok/s. The rank-1 MTP idea remains untested by this run.

## Artifacts and checks

- Harness and tests: `experiments/t64_quality/specdec_acceptance_v1.py` and `experiments/t64_quality/test_specdec_acceptance_v1.py`; protocol note: `docs/research_notes/2026-10-19_specdec_acceptance_v1.md`.
- Unit tests: 6 passed with the configured local Python and an NVM pytest basetemp.
- Aggregate machine-readable metrics (scratch): `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/multi-position-study/dory-stageA-acceptance.json`.
- Worktree commits: `48275187` (harness, tests, protocol note) and `7509062c` (per-window progress). The branch was created from `origin/main` at `e6d5b893`; it was not pushed.

No raw Stage A text or generated continuation text is in the report, the committed files, or the aggregate metrics JSON.
