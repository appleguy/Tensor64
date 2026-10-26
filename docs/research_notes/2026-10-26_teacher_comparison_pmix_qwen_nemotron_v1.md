# Shared teacher score comparison: Qwen vs Nemotron Lightning

**Status: UNCLEAN.** This reports the approved scoring comparison and its pairwise `p_mix` calculation from one shared WRX run set serving both WRX testing and t64-training teacher scoring. The owner selected `p_mix` only (100% weight); AA v4.3.2 `PUBLIC MEASUREMENT` has 0% weight. Both candidates remain eligible. This report does not freeze a shortlist or declare a winner.

## Panel results

BPB is bits per original UTF-8 byte; lower is better. Stage A clean names the clean evaluation panel; the score is still UNCLEAN for training/evaluation disjointness. `p_mix` is the empirical paired bootstrap probability that a teacher has lower five-domain raw-byte-weighted BPB. The difference is Qwen minus Nemotron, so negative favors Qwen.

| Panel | Documents | Raw bytes | Qwen BPB | Nemotron BPB | Qwen − Nemotron | 95% paired bootstrap interval | p_mix Qwen | p_mix Nemotron | Tie |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage A clean | 499 | 2,588,362 | 0.839243058963 | 0.862487779368 | -0.023244720406 | [-0.028529182586, -0.018887079553] | 1.000 | 0.000 | 0.000 |
| Stage B full | 2,499 | 8,661,677 | 0.818059832311 | 0.836473923895 | -0.018414091584 | [-0.021304762251, -0.015809441816] | 1.000 | 0.000 | 0.000 |
| Stage B unflagged | 2,420 | 8,290,724 | 0.818206050628 | 0.833020015354 | -0.014813964727 | [-0.017187242096, -0.012757206110] | 1.000 | 0.000 | 0.000 |

All 10,000 replicates favor Qwen in each observed panel (`p_mix=1.000` for Qwen; `0.000` for Nemotron; no ties). This is the result under the selected resampling scheme and fixed panel shares, not a shortlist decision. Keep both eligible pending the student-level comparison against the fresh CE-only baseline.

## Five-domain raw-byte rows

Each domain BPB is recomputed from its sampled raw bytes. “Share” is the observed share of the panel’s total bytes used as the fixed weight in every replicate. The interval is the descriptive 95% percentile interval for the paired domain delta.

| Panel | Domain | Docs | Bytes | Raw-byte share | Source clusters | Qwen BPB | Nemotron BPB | Qwen − Nemotron | 95% paired interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage A clean | books | 103 | 790,463 | 30.539% | 103 | 0.924848335655 | 0.970061404565 | -0.045213068910 | [-0.061216910395, -0.032725850130] |
| Stage A clean | QA | 101 | 287,759 | 11.117% | 1 | 0.977049398765 | 0.995782222371 | -0.018732823606 | [-0.018732823606, -0.018732823606] |
| Stage A clean | recent encyclopedic | 93 | 566,399 | 21.883% | 1 | 0.793663747724 | 0.796885795254 | -0.003222047530 | [-0.003222047530, -0.003222047530] |
| Stage A clean | science | 100 | 513,949 | 19.856% | 100 | 0.719316054358 | 0.753742800991 | -0.034426746633 | [-0.039049172950, -0.029945556235] |
| Stage A clean | web-edu | 102 | 429,792 | 16.605% | 99 | 0.793010513990 | 0.791887640172 | +0.001122873818 | [-0.008819139723, +0.012605254712] |
| Stage B full | books | 500 | 2,254,723 | 26.031% | 500 | 0.902365526710 | 0.953167794397 | -0.050802267687 | [-0.060779882942, -0.042372301999] |
| Stage B full | QA | 500 | 1,545,257 | 17.840% | 12 | 0.912469283675 | 0.917997618479 | -0.005528334804 | [-0.011650257356, -0.000315979118] |
| Stage B full | recent encyclopedic | 500 | 1,594,498 | 18.409% | 1 | 0.746975472916 | 0.748759267859 | -0.001783794943 | [-0.001783794943, -0.001783794943] |
| Stage B full | science | 500 | 1,486,297 | 17.159% | 500 | 0.723547577528 | 0.756595586096 | -0.033048008567 | [-0.034842465307, -0.031315932283] |
| Stage B full | web-edu | 499 | 1,780,902 | 20.561% | 457 | 0.771928319096 | 0.763194408206 | +0.008733910890 | [+0.004799651255, +0.012819442000] |
| Stage B unflagged | books | 429 | 1,920,185 | 23.161% | 429 | 0.916891650835 | 0.957871150524 | -0.040979499688 | [-0.049296419287, -0.034655117540] |
| Stage B unflagged | QA | 499 | 1,540,324 | 18.579% | 12 | 0.912109821801 | 0.917776860066 | -0.005667038266 | [-0.012036232295, -0.000482662700] |
| Stage B unflagged | recent encyclopedic | 500 | 1,594,498 | 19.232% | 1 | 0.746975472916 | 0.748759267859 | -0.001783794943 | [-0.001783794943, -0.001783794943] |
| Stage B unflagged | science | 493 | 1,454,815 | 17.548% | 493 | 0.723249837416 | 0.756320144732 | -0.033070307316 | [-0.034802548492, -0.031261396574] |
| Stage B unflagged | web-edu | 499 | 1,780,902 | 21.481% | 457 | 0.771928319096 | 0.763194408206 | +0.008733910890 | [+0.004867462746, +0.012741047558] |

## Method and interpretation

- The helper paired each Qwen and Nemotron row by stage and document ID, then checked domain, raw-byte count, flag state and NLL-to-BPB consistency against the Stage A/B manifests. It joined 2,998 documents: 499 Stage A and 2,499 Stage B; 79 Stage B documents are flagged, leaving 2,420 unflagged.
- For each of 10,000 replicates (seed `20261025`), it sampled the observed `author_or_site_cluster` values with replacement separately within each of the five domains, including all paired documents in each selected cluster. It recomputed each domain BPB from sampled NLL and bytes, then weighted the five domain results by that panel’s observed raw-byte shares. The same replicates compare both teachers.
- Cluster support is sparse for some rows: Stage A QA and recent encyclopedic each have one source cluster; Stage B QA has 12 and recent encyclopedic has one. Their bootstrap intervals are degenerate or based on very few independent clusters. The 10,000 draws do not create more independent sources, so those intervals are weak evidence about new source populations.
- `p_mix` here is a descriptive pairwise measure on the scored teacher panels. It does not establish student distillation gain. The decision target remains paired student-level gain versus the fresh CE-only student baseline.
- General, SimpleWiki and Facts are unmapped training strata. No crosswalk from those training strata to the five evaluation domains is claimed. AA v4.3.2 is not blended into the selector; weight is 0%.

## UNCLEAN status and limitations

Every affected score and this paired composite remain **UNCLEAN**. The available scoring receipts establish per-document scoring, but the separate item-level receipt proving disjointness across training, selection, confirmation and student lockbox is missing. The General training index has 178 locked-evaluation hits; retain that disclosure with the full and unflagged panels. The unflagged sensitivity excludes the 79 Stage B documents selected by the declared `matched >= 80` containment sidecar rule; it does not repair the missing disjointness proof.

Qwen’s GGUF metadata identifies the artifact as Base, but a conversion record binding this Q4_K_M file hash to the local HF base snapshot is not available. Nemotron is the scored Lightning Base artifact. Gemma remains unscored until its GGUF lineage to HF base revision `24548b62` is verified or the owner directs otherwise.

## Run provenance and health

| Candidate | Route and device | Result | Guards and caveats |
|---|---|---|---|
| Qwen3.5-35B-A3B-Base Q4_K_M | llama.cpp b11846 CUDA; WRX GPU1 RTX 4090; all model layers resident; 1,024-byte scoring windows; 2025-10-25 09:52:26–11:39:02 PDT | Exit 0; finite; 0 retries; 2,998 docs; 6,395.839 s including model load; 5,879.305 forward positions/s | No fatal/uncorrected WHEA or driver reset; corrected Event 17=56 during run vs baseline 6/15m, informational under owner ruling. |
| Nemotron-3.5-Lightning-30B-A3B-Base Q4_K_M | Isolated llama.cpp b11846 scratch leafpatch; `CUDA_VISIBLE_DEVICES=0`; WRX GPU0 RTX 4090; 54/54 layers resident; batch 1,024, 8 sequences; 2025-10-25 22:03:46–2026-10-26 01:15:56 PDT | Exit 0; finite; 0 retries; no guard stop; 2,998 docs; 11,529.47 s including model load; 307.013 forward positions/s | Peak 24,133 MiB, minimum free 431 MiB under owner-approved zero-floor exception; no OOM, hard WHEA or driver reset (supervisor count 0; health field null). Corrected Event 17=209 vs baseline field 17, informational. No BIOS/clock/power/reboot change; reported 350 W policy. |

Nemotron receipt metadata labels `run.gpu` as GPU1, while the fresh admission, health, Windows device UUID/bus and `CUDA_VISIBLE_DEVICES=0` identify GPU0. Preserve the raw receipt and this discrepancy; the report uses the verified GPU0 identity. The two throughput figures describe different score routes/configurations and are not used to rank teacher quality.

WRX run directory: `T:\z-scratch\t64q1\teacher_score_20261025\runs\nemotron35_base_q4km_gpu0_leafpatch_retry2_20261025`. Local copied bundle: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/leafpatch_retry2_20261025/final_20261026/`; its `copy_manifest.json` SHA is `502119183f7c9aab40557368313f70b9d3d6753371cf913a5089abd17d1c3c84`. WRX's `FINAL_REPORT.md` SHA is `e1ef46ea50571818d81b1e12457ca556991c847c18b8e08b3257130de8861328`.

## Hashes and row-level artifacts

All hashes below are SHA-256. Files in the external evidence root are preserved outside Git at `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/`.

**Evaluation inputs and flags**

- Stage A docs: `f1d3e7f44ba935f26562b3f83ed1824c9f97ab534f5acad0f024226d23296e94`; manifest `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB2/stageA_clean/manifest.jsonl` SHA `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee`.
- Stage B docs: `bc53d3cbc82a320eb3029b3cda4ab0a9b7f4f11eac2e05bc7885e3b14c3692f9`; manifest `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB_final/manifest.jsonl` SHA `0ffd757a2170dbe634921a34635517103ae0e7f3e853b240ba5e0946d569b360`.
- Stage B containment flags `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_inputs/2026-10-25_stage_b_containment_flags_v1.csv`, SHA `f98545b19a9f18cd6a34826908337cbe8bb2003f6bbac6ff5c284761f9eaa933` (279 candidate rows; the approved `matched >= 80` rule selects 79 unique Stage B IDs).

**Models and scoring receipts**

- Qwen Q4_K_M GGUF SHA `312b8fad2b5ff8c941e7fa8efd013d67b426ad46279e592de615e57b865ce0c8`; tokenizer SHA `fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927`; per-document JSONL `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/qwen35_base_q4km.documents.jsonl`, 2,998 rows, SHA `39477b5240ee054c86605e78859276da01dcce0fd7dc21af7f82ae0e515e57f9`; receipt SHA `f2078eb7c26fbcd66f343cd32aefa5a9428954a4cd2e2a06108d4a6e1466977a`; health SHA `d3015858158c4ea3de068ec763d3a9c9fedf6826fea4f4ef23cee4be204d68be`; run manifest SHA `52055134e36008433f7c644928c8deecd055b3a8bdec7d2b43bb90fb297ccf75`.
- Nemotron Q4_K_M GGUF SHA `3cada533ea50f9d3b65c884c201b98d561269b7a25103525b19c73701dde493a`; tokenizer SHA `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`; IDs sidecar SHA `19b6ecd15c244ac1db506b4b8b2a0365059fe478913576de08fbb1b8e04ffeb5`; metadata sidecar SHA `0cb2c492e61eda6e3d88c4ae4c20537ceac4f4175d60807ece7b440f794fb233`.
- Nemotron per-document JSONL `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/leafpatch_retry2_20261025/final_20261026/documents.jsonl`, 2,998 rows, SHA `bbfb5fe413b1fa5d1d969e1ad6acf4c96d975fab990ece26c496172c093c25a3`; admission SHA `71c0420d55036f2749ca31b7d8157cdc5a3ba3022a8e6a3ad17377c087656339`; receipt SHA `6d362c2cb2e97192080fe54ba4cbc89d18d961d6092025fbb1bf4e4950d25d39`; health SHA `0c6254a7d4205cefc3574c8a39ce44131b27c9ca43b86e9ac87fcb72277e1d14`; aggregate `scores.bin` SHA `b6cc86aa1243eb04f102c15311b42b63de49373f640c67bc7cff4c54c35b134e`; aggregate log SHA `53be3cd3b3aa47a20771290388a373bef2f243f13321064e3f11186531e9397d`; telemetry SHA `6b29d51340fd551a3b31bef82ae0c0a98264c45ad813e29af79eafbef6e73331`; supervisor SHA `b2ecbba86c92a29f9b95adcea057c876b73415fe24f38dccd555ae4d516c05fa`.
- Nemotron scorer SHA `03d5b64119b96b1146355f022e2e28ccd8518a74cca99921ec445274d1492a5b`; llama.cpp base source HEAD `1a24df163920a4744a95373d178d790b72a9bb2f`; applied patch SHA `a71cd96821413adc566f336732c5cde010f6a32aee84016eef054eafa4a0c890`. It is not byte-identical to the authorized candidate file SHA `69ae35791abc11bd5f8f68dca8eac01fccfaba099f02f9ac9f4ce8d3c9d90ac0`: the candidate had an incomplete hunk header; the regenerated patch keeps the same single backend-selection condition, with consumer-op capability checks unchanged. Installed runtime was untouched.

**Paired analysis outputs**

- Joined paired per-document rows `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/paired_pmix_analysis_v1/result_retry2_20261026/paired_documents.jsonl`, 2,998 rows, SHA `77d005373086e5a10ad6e68c7be32ba6dcf71eaad5177bbaff3514bfd8c1611b`.
- Machine-readable report `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/paired_pmix_analysis_v1/result_retry2_20261026/pmix_report.json`, SHA `155e010936bda1a32c063825ee9025cd6843683af98281da4798874996133af8`. Analysis helper source SHA `93274878d08dda490fc21de5664406401e71a11e639a721beb5104ca69fbe020`; binary SHA `20b886b9307e8f1ba71971d934be4a7b0a0f15a886ace7b63bbc3ac9ec58bf38`.

## Candidate inventory freeze

After this score report, the existing frozen v3 candidate inventory was re-hashed unchanged at SHA-256 `a9dc74f6551c0bef1caefb61f5defcf75083587dcf207772cb9a29a139d06031` (`docs/research_notes/2026-10-25_teacher_v3_candidate_manifest_frozen_v1.json`). Its source draft SHA is `1a618c2a2342aef8f590e8f2795589fbb8d305cdd372867a9f267ad480805e55`. The follow-up ledger entry records this post-score freeze confirmation and updated score status. This freezes candidate inventory/metadata only; shortlist stays open and both measured candidates remain eligible.
