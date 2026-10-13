# Tensor64 Ultra: persona-free existing-assistant SFT, independently verified

**October 13, 2026.** Training remains **native Windows on WRX80 CUDA only**. Owner priority: **general English, facts, helpful multi-turn conversation, no programming training, no authored Ultra persona**. Preserve all earlier checkpoints, inference, N64 and tape. Character/persona research and its locked eval remain on ice.

## Real work completed and independently verified

**Source**: immutable existing `HuggingFaceTB/smol-smoltalk` revision `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`; 460,341 train records, 24,229 test records across five SHA256-pinned Parquet files under `T:\z-scratch\t64q1\external_assistant_source_20261013_v1`. No conversation/persona generation.

**Filtered v1**: `T:\z-scratch\t64q1\external_assistant_filtered_20261013_v1` contains **366,155 accepted train conversations** and **882,818 assistant turns**; filtered file SHA and all original shards rehashed again. Entire records dropped including 553 explicit refusal/AI-self-description matches, 70,484 system-role/persona-bearing examples, 17,542 suspicious identifiers, and 127 exact duplicates against the original test or train. Filter is regex/heuristic, not proof that refusals, PII or unsafe content are absent.

**Compiled frozen 8K v8 SFT**: `T:\z-scratch\t64q1\data_existing_sft_8k_20261013_v1`; independent full-file SHA audit confirmed **355,188 training documents, 351,162,998 token positions, 301,570,856 assistant-target positions**, plus **10,967 heldout documents, 10,868,134 tokens, 9,343,177 assistant-target positions**. Document index ranges are contiguous and exact-document SHA overlap between train and val is **zero**. Frozen tokenizer SHA `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66` unchanged. Raw Parquet + filtered JSONL + all token/assistant_mask/span files + pretrained/final checkpoints independently rehashed. Receipt: `docs/research_notes/2026-10-13_persona_free_SFT_v8_independent_source_checkpoint_audit_v1.json`.

**Legacy v5 stopped correctly** after completing its currently active D18 reinjection study. New persona-bearing `canary_A2_12step_dense` stage was prevented by create-only owner guard; v5 journal ends `SERIES_HALTED` with the expected guard message. Reverified final/latest SHA256 for the completed E0/EH, D12, D18 and D18 reinjection 20k studies, including D18 reinjection final SHA prefix `c0e1bae85af27e62`. No subsequent mixed-persona A2/M3 stages launched. Prior waiting v6/v7 coordinators were stopped before any training; their historical journals remain.

## CUDA SFT stages finished and checkpoints preserved

`T:\z-scratch\t64q1\runs\persona_free_existing_assistant_SFT_20261013_v8` completed both stages, using **no newly authored Ultra persona or generated assistant text**. The base checkpoint is historically mixed **G11 80k**, which had 2% authored-persona exposure; the new SFT itself uses persona fraction **0**. Label masks suppress user-side loss and keep windows within document boundaries.

| Stage | Steps | Context tokens | Assistant supervised tokens | Heldout assistant NLL | final.pt SHA256 |
| --- | ---: | ---: | ---: | ---: | --- |
| G11 initialization | 80,000 prior | prior source | prior source | 2.914475 on v8 SFT val | `972e0eee…` |
| 48-step QAT canary | 48 | 98,304 | 78,610 | 3.003484 | `920fb7c45ac5…` |
| 2,000-step assistant-only SFT | 2,000 | **8,192,000** | **6,478,885** | **2.427717** | `14f71b3a26eb…` |

These heldout results are based on the old v8 corpus only, which has exact doc-disjoint splits but not the later **prompt-group and external test prompt decontamination**. Do **not** use this NLL as an apples-to-apples model ranking against the newer v3 corpus.

## Actual autoregressive samples, not templated outputs

Source private, SHA-bound: `T:\z-scratch\t64q1\runs\G11_base_vs_persona_free_SFT96_outputs_20261013_v1.json`. Generated entirely **read-only on WRX80 CPU**, 96 newly sampled tokens maximum, identical seed 1996, temperature 0.7, top-k 40, from verified G11 and v8 final checkpoints. Four fixed English/facts tests plus two instruction/multi-turn prompts. All generated continuations retained unedited in the JSON.

| Question | G11 output | v8 SFT output |
| --- | --- | --- |
| Expansion Pak 4→8MiB memory | Incorrectly calls it an 1791 'Expansion Pak War' and computer security system | Incorrectly calls it a nineteenth-century social/information revolution |
| Weather vs climate | Grammatically plausible but cannot define distinction | Invents 'Sacci's climate' and unrelated seasonal language |
| Why leap years | Rambles about tablets and pricing | Talks about town investment and tours |
| Saturn's rings | Incorrectly discusses the Sun and nonsensical names | Incorrectly claims mathematical/topological ring layers |
| Room humidity: exactly two steps | Suggests a fictitious humid 'dish' procedure | Generates Python `try-except` code despite an ordinary humidity question |
| Follow-up after black-screen N64 cable/cartridge checks | Nonsensical cartridge 'disclose eye' steps | Suggests a smartphone app/video, largely misses appropriate troubleshooting |

**Conclusion:** NLL improved, but a 2k-step SFT is **not an instruction/factual competence success**. Most importantly, the old v8 source permits programming outputs contrary to the owner's later **English/facts, no programming** directive. Do not promote it as the preferred Ultra model.

## Clean v3 English-only data now available

Another active dataset lane independently acquired ~1.22B general/reasoning train tokens and prepared a *stricter* existing-assistant SFT version, **no programming examples, no authored persona**, with exact first-user-prompt grouping and exclusion against an external SmolTalk test prompt list:
`E:\Tensor64\corpus-cache\compiled\sft_english_external_test_disjoint_v3`.

- **252,890 train dialogues / 270,420,897 tokens**; **7,797 validation dialogues / 8,398,370 tokens**.
- 91,637 programming/code-fenced dialogues quarantined; a further 13,831 examples excluded for exact first-user-prompt overlap with 23,478 external test prompt hashes.
- Six data/mask/span files, tokenizer SHA and manifest pinned; *semantic* near-duplicate clearance and rights for any public release are not established.
- E: had **41.43GiB available**, just above a conservative **40GiB free** floor, so no extra large copies should be made there.

Clean v3 corpus preparation was performed by a separate owner-authorized lane. It is **not equivalent** to the previously trained v8 corpus.

## Clean v9 attempt and safety gate

A separate create-only source-clean QAT SFT successor was prepared under `T:\z-scratch\t64q1\runs\persona_free_clean_SFT_english_v3_20261013_v9`, using the exact historical G11 init SHA, v3 252,890/7,797-source guards, frozen tokenizer, no persona, and the same 48+2,000 step sequence. Its preflight **correctly halted before training** because the RTX 4090 reported **20,644MiB VRAM used, just 3,499MiB free**, below the established **11,500MiB free** safety admission threshold. The owner-protected inference/resource state was not changed. Journal ends `SERIES_HALTED`; **no v9 model checkpoint or GPU training** occurred.

Do **not** weaken the VRAM guard or kill/restart inference to force v9 training. When CUDA resources are safely idle under owner policy, reattempt under a **new create-only experiment root**, with independent source rehash and exact heldout prompt protection. A prior v9 failed root is intentionally immutable.

## Highest-value continuation

1. Inspect CUDA availability and keep inference and unrelated services intact. If insufficient idle VRAM, focus on read-only evaluation, data/provenance and N64 architecture work. Do not queue competing trainers.
2. When safe, run native WRX80 CUDA **clean-v3 assistant-only canary and matched 2k/longer SFT**, comparing from exactly the same G11 base checkpoint. Include same-set heldout NLL for both and true 96–128-token generations, with source-prompt exact disjointness and no code prompts.
3. Dedicate more training compute to **code-free, source-disjoint English/general facts** (the independently built ~1.22B-token corpus) *before* assistant SFT. Do not keep boosting 2k SFT with weak factual G11 as the base and confuse stylistic changes with knowledge acquisition.
4. For larger MoE, recurrent, Engram and QAT research, use newly approved curricula with 0 authored-persona exposure and no programming tasks, and protect the fixed 8K tokenizer until quality studies justify change.
