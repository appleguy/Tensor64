# Grade: GLM-5.3 Flash P2 on upstream colibri e0db083c Vulkan dense chain (WRX80 cuda:1), 2026-10-18 13:45 PDT

Answer: NVM `benchmarks/colibri-optimization-20261014/wrx80-owner/wrx-results-20261018/flash-P2-upstream-vkchain/answer.md`.
Run: 681 / 2573 / 807 tok, stop, 1379 s, decode 2.24 tok/s (cuda:1, the slower display GPU). Compared with Flash P2 on the
current engine (`flash-P2-2c4374f`, graded useful) and Full P2 (`2026-10-18_glm_full_wrx80_p2_grade_v1.md`).

**Grade: useful - at least on par with the current-engine Flash P2 (single sample).**
- Best argument of the three P2 answers: 0.6M constraint-SFT tokens matched 41.4M open-SFT tokens on prompt-strict (69x
  data for nothing), and EOS 98-100% with medians under the cap rules out truncation. Correct use of the S4 epoch null.
- Concrete, budgeted arm (60K prompts x ~120 tok = 7.2M, 80%+ constraint, 1 epoch, DPO as a gated follow-up).
- Errors: proposes ~120-token answers against the 96-token cap set in the prompt (Flash current engine and Full both kept
  <=96); does not weigh the S3 2-epoch gain (.008 -> .075) when choosing one epoch. Gate (prompt-strict >= 12%) is looser than
  the adopted >= 15%; keep ours. Prediction 12-18% (point 15%) is consistent with the other two answers (15-25%, 15-22%).
- Speed: 1.27x faster decode than the current engine even on the slower card; 17% shorter wall.

Decision input for the GLM-WRX80 Lead: no quality regression is visible from the upstream chain on this prompt; adopting
it as the WRX Flash eval default is fine from Tensor64's side. Bit-level output differs from the current engine (expected).
