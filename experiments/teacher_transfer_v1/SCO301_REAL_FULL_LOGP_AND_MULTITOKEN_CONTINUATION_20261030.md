# SCO-301 native teacher probabilities and bounded multi-token completion

2026-10-30 PDT. **Mission:** Lightning Teacher Match, Tensor64. **Existing Slices:** SCO-301 (research/projection), SCO-295 (scoring), SCO-302 (matched student eval), SCO-309 (source curriculum). **Evidence:** HOST GPU-RECORDED / CPU REPROJECTED / UNCLEAN for the numeric study. Toy oracle is CPU SYNTHETIC. No new GPU model load, new training, paid inference, or tokenizer/weight edit during this study. Prior vocabulary-only healing remains owner-paused.

## Genuine probability audit on existing original-teacher run

Discovered a **completed immutable 3,380-row 128,000-logit FP32 log-probability recording** from a prior approved native WRX GPU1 BF16 versus professionally published Q4_K_M comparison. This is the **unmodified original LFM2.5-8B-A1B-Base teacher**, not an LFM 16K healed model and not Qwen3.8. Source format `T64LP001`, 20-byte header, 128,000 output IDs per position, 16 train-only windows; both logged files 1,730,560,020 bytes. Score position window/row identities and gold NLL values agree with 3,380 sidecar entries; all four historical sequence jobs ended successfully. The source `INPUTS.json` labels role `train` / `UNCLEAN` and exact original teacher tokenizer SHA `c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689` and **ACTUAL Ultra Lightning16K** SHA `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`. This panel is not independent model-quality evaluation.

Mapped **all full original 128K output probabilities** into Ultra's 16,384 unchanged target token IDs plus one residual class. Mapping SHA `9c6db7ff93bb9801f57466705f08e3de9d460122036e568e7380607b47b8e3c7`; EOS alignment source LFM `<|im_end|>` ID124900 → Ultra EOS0, student PAD1 receives zero mass. All probability normalization and mapped 16K+residual mass are verified before computing topK. Teacher output holes (2,983 IDs) and 123 non-EOS native specials are distinct residual categories.

| HOST metric, row-weighted over 3,380 genuine probabilities | BF16 | Published Q4_K_M |
|---|---:|---:|
| Mean unmapped residual mass, conservative mapping | 0.016757% | 0.018626% |
| Median residual mass | 0.000164% | 0.000165% |
| Maximum residual mass | 19.4439% | 23.6884% |
| Mean residual from unassigned output IDs only | 0.000160% | 0.000163% |
| Mean full-projected top-32 student probability retained | **91.5621%** | **91.3426%** |
| Mean full-projected top-64 probability retained | 94.4247% | 94.2524% |
| Mean full-projected top-128 probability retained | 96.4609% | 96.3379% |

Paired BF16→Q4 **first-hop projected KL** mean **0.0261546 nats/position** (median 0.0118703). Quantization KL, not student answer quality. Source top32 average 91.0545% BF16, projected top32 91.5621%; **project source logits BEFORE topK truncation**. The projected top32 discarded mass averages **8.4379%**, too large to pretend a full dense teacher distribution can be reconstructed from top32 without an explicit tail/approximation.

## Actual explanation of residual outliers and revised terminal policy

The largest conservative residual spikes are driven by LFM source **`<|endoftext|>`** ID124895, whose BF16 source probability reaches 19.4438% on an actual row; this is a *different* native token from LFM message-end `<|im_end|>` ID124900. Mapping document EOS→Ultra EOS0 in **verified prose/answer-final contexts**, in addition to the already mapped message EOS, changes exactly ONE source ID in the immutable projection array. Original teacher/student tokenizers, logits, weights and teacher EOS config are untouched. Keep this as a **separate context-scoped policy**, never an unconditional reinterpretation of role boundaries.

Real paired reproject result, unchanged 3,380 rows:

| Conservative versus context-eligible dual-EOS projection | Conservative BF16 | Dual EOS BF16 | Dual EOS Q4 |
|---|---:|---:|---:|
| Mean residual probability | 0.016757% | **0.00024865%** | **0.00024905%** |
| Maximum residual | 19.44% | **0.04107%** | **0.03213%** |
| Rows above 0.5% residual | **8 BF16 / 7 Q4** | **0** | **0** |
| Mean projected top32 retained probability | 91.5621% | 91.5764% | measured separately in receipt |

Dual-EOS map SHA `4f9a7eb8a09648770e0f7751366e1a66b8ff8c65fdcae919bcf6eb486c574212`, compiled from **just** source ID124895→Ultra EOS0. This improves probability accounting; production requires prompt/response terminal semantics verification. Source-other-specials and output holes still explicitly accumulate as residual.

## Why completing multiple teacher tokens matters

The original teacher source vocabulary has **11,746 ordinary token pieces that are a strict byte-prefix of at least one longer Ultra native token**. On the *real* 3,380 BF16 rows, their combined probability mass averages **61.0703%** (median 68.1204%), Q4 **60.9420%**. This is **potential prefix ambiguity**, not 61% *wrong* projected mass: it shows many likely teacher next tokens could need future predictions to determine the precise first canonical Ultra token. The reverse class, source token longer than mapped student prefix, has 108,585 lexical members, with separately measured real mass in the private receipt. The >99% one-hop exactness reported by BPM on selected math/coding benchmarks is not established here.

Implemented `sco301_multitoken_completion_oracle_v1.py`, a bounded **conditional teacher-token path enumerator**. It respects distinct teacher token histories, tests whether each emitted byte sequence completes the student byte prefix, follows genuine conditional distributions for incomplete paths, explicitly counts unexpected native special mass, and provides proven **[lower,upper] probability bounds** when depth/beam/query limits prevent an exact answer. A toy branch oracle has `P(bytes starts with abc)=0.5725`: naive one-hop=0.20, two teacher hops lower/upper=[0.505,0.580], and three hops yields the exact 0.5725. Also tests multi-byte UTF-8 splits, unknown native special handling, history separation and invalid probabilities. **12/12 toy tests passed.** This measures **byte-prefix cylinder events**, which can overlap (e.g. events 'a' and 'ab') and therefore **CANNOT be treated as a normalized student next-token categorical distribution**. Completing the conditional event and resolving canonical BPE tokenization/lookahead is subsequent algorithmic work.

Literature underpinning:
- Wang et al., *Cross-Tokenizer On-Policy Distillation via Byte-Prefix Marginalization*, July 2026, https://arxiv.org/abs/2607.22334. Reported paper results are on other teacher/student/task pairs; do not import reported >99% exactness to Tensor64.
- Singh et al., *Cross-Tokenizer LLM Distillation through a Byte-Level Interface*, ACL CustomNLP4U 2026, https://aclanthology.org/2026.customnlp4u-1.9/. Byte-level auxiliary head is another separate controlled student training arm.

## Next measurement decision

1. **Good immediate path:** use the native teacher original tokenizer and the verified dual-EOS policy on contexts where its semantics are correct; record full-logit→Ultra projection with adaptive postprojection topK plus tail and orphan mass. Do not train student from a top32-only *native source* cache as though it were full.
2. **For high-quality exactness:** build canonical next-Ultra-token event scoring with conditional teacher continuations, not merely byte-prefix cylinder events. A strict-prefix candidate must be disambiguated using future teacher probabilities, stopping/eos and BPE merge rules. Bound computational branches and report uncertainty when paths cannot be resolved.
3. **When host heavyweight reservation clears:** score a small TRAIN-only native model sample on Qwen3.8-27B UD-Q4_K_M and/or original LFM, verifying actual source-id semantics and non-thinking chat template. The Qwen artifact is independently staged and hashed but was NOT loaded in this run. Compare accepted answers/hour and real projected student-token KL/entropy; avoid equating teacher standalone quality with student utility.
4. **Finally matched student CE vs +KD:** do not restart owner-paused LFM 16K vocabulary-healing; preserve currently scoped source-role masks and ENGRAM identity. Use source-family-disjoint eval, same student initialization, same optimizer/token budget and N64 QAT, then compare actual 24–64 token answers and EOS.

## Reproducible inputs and artifacts

Source score run: `E:/Tensor64/sco265/8b_imatrix/run_20261030T0210Z_gpu1_retry4/` with completed BF16 and Q4 `reference.logp` and sidecars, `SEQUENCE_EXIT.json`, and panel. Pinned logp hashes BF16 `e26b81f942b813d2ee499502a155d46fcd37e63ddf6c0462fd333e1ca94e2583`, Q4 `8826ec998bd78f21f346244dfdcc91e99f3a3c07bf0c0515ca4a4b716fbb2c97`. Source role manifest SHA `8e05e04664055bfc4c5deb6d1ca476eccc09e8207aca4229ac3f5d913869e0aa`. Prior 16-prefix panel SHA `8abf70208acfb40ea934f1583e9d78c2e288b84982b68a024b8b97b097adc505`. All exact input hashes are also in CPU auditor receipt.

Private, preserved on Mac Pro at:
`/Volumes/NVM/Tensor64-Private/working/training_panel/sco301_real_probability_20261030/`:
- `UNCLEAN_real_full_teacher_prob_projection_20261030.json` SHA `68e0d1627157733c99b245d9a9dc99459b6ba60b8b6bca73fb35b6883f75e89a`
- `UNCLEAN_real_teacher_multihop_relevance_20261030.json` SHA `ec36cacfa66c479fd3c0061c63867aa8bcbd1ada19aed7d19f5c3bdd6a9d9089`
- `UNCLEAN_real_teacher_dual_terminal_eval_20261030.json` SHA `aba868cb409495a753d362aa01771a423ea055704fc5231a1b63d755833161ab`
- `UNCLEAN_LFM_to_Ultra_BPM_dualterminal_20261030.json` SHA `4f9a7eb8a09648770e0f7751366e1a66b8ff8c65fdcae919bcf6eb486c574212`.

Source code/CPU tests under `experiments/teacher_transfer_v1/`: `sco301_real_full_logp_projection_v1.py`, `sco301_real_continuation_mass_v1.py`, `sco301_terminal_policy_projection_v1.py`, `sco301_real_dualterminal_eval_v1.py`, and `sco301_multitoken_completion_oracle_v1.py`, with narrow tests. No private raw text copied to Git. Long vocab-only teacher healing OWNER-PAUSED. WRX GPU2 reserved GLM still active; all new analysis was offline CPU and left existing model reservations/agents unaffected.
