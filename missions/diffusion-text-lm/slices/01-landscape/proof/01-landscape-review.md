# Independent review: diffusion text LM landscape

Reviewed: 2026-10-27
Target: `docs/research_notes/diffusion/diffusion_text_lm_landscape_v1.md` at commit `8489c99e`.
Result: **PASS** for the claims assigned below. I opened each cited paper or model card directly. This review covers the assigned claims, break-even arithmetic, and verdict; it does not certify the rest of the landscape table.

## Primary-source checks

| Claim in the findings note | Result and primary-source locator |
|---|---|
| BD3-LM, block width 4: generation PPL 25.7 vs AR 14.1 at 1K NFEs | **PASS.** BD3-LM v3, Table 7 lists AR 14.1 and BD3-LM `L′=4` 25.7, each at 1K NFEs for 1,024 generated tokens. Appendix C.5 distinguishes the 5K scheduled diffusion steps from network evaluations after denoiser-output caching. This is GPT-2-Large generative PPL, not likelihood. [BD3-LM v3](https://arxiv.org/pdf/2503.09573v3) |
| BD3-LM, single-token tuned result: AR and BD3-LM both 22.88 after 16B tokens | **PASS.** Table 1, LM1B test PPL: AR 22.88 and `L′=1` BD3-LM with tuned schedule 22.88; the table caption specifies 16B training tokens. [BD3-LM v3](https://arxiv.org/pdf/2503.09573v3) |
| MDLM on LM1B: ≤27.04 vs AR 22.32 at 33B tokens; ≤23.00 vs AR 20.86 at 327B | **PASS.** Table 1 lists 110M-parameter MDLM likelihood upper bounds `≤27.04` and `≤23.00`; the retrained 110M Transformer controls are 22.32 and 20.86. The paper's §5.1 says these token budgets correspond to the matched training runs. The note correctly preserves the bound marker. [MDLM v2](https://arxiv.org/pdf/2406.07524v2) |
| SSD-LM: 25-token blocks and 1,000 denoising steps per block | **PASS.** SSD-LM §4.2 sets test decode block size `Bdecode=25`; its Limitations reports `Tdecode=1000` for generating the next 25-token block. BD3-LM Appendix C.5 separately sets 25 steps for its equal-total-generation-step comparison; BD3-LM Table 7 reports SSD-LM PPL 281.3 at 1K NFEs and 37.2 at 40K NFEs, against AR 14.1 at 1K. The 25-step comparison is BD3-LM authors' comparison setting, not an SSD-LM claim. [SSD-LM](https://aclanthology.org/2023.acl-long.647.pdf), [BD3-LM v3](https://arxiv.org/pdf/2503.09573v3) |
| FS-DFM: 8 steps match a 1,024-step DFM baseline for 1,024-token generation | **PASS.** The v5 abstract and conclusion state this result for a similar-size DFM model. The note correctly says this is DFM-to-DFM evidence, not an AR-quality comparison. [FS-DFM v5](https://arxiv.org/pdf/2509.20624v5) |
| D3PM absorbing: PPL 76.9 vs Transformer 43.6 at 1,000 steps | **PASS.** D3PM v3, Table 2 lists 76.9 ± 2.3 for absorbing D3PM in the 1,000-step column and 43.6 for the Transformer row. [D3PM v3](https://arxiv.org/pdf/2107.03006v3) |
| MDLM-OWT card declares Apache-2.0 | **PASS.** The Hugging Face model page's metadata declares `License: apache-2.0`; this verifies the card declaration. [MDLM-OWT model card](https://huggingface.co/kuleshov-group/mdlm-owt) |

## Break-even arithmetic and verdict

**Arithmetic: PASS.** Given streamed weight size `W`, `K × W / M < W` reduces to `K/M < 1` (equivalently `M > K`). The note's examples compute correctly: `8/1024 = 0.0078125`; `1000/512 = 1.953125`; `1000/25 = 40`; the equal-NFE SSD-LM comparison is `25/25 = 1`; and BD3-LM's 1K NFEs over 1,024 output tokens is about one NFE per output. These are weight-traffic ratios from the stated inputs, not measured Tensor64 performance.

**NEEDS-MORE: YES.** The reviewed evidence has no point that jointly demonstrates AR-quality at matched budgets and `K/M < 1`: BD3-LM's exact likelihood match is at `M=1`; its `M=4` generation result is worse than AR at about one NFE per output; MDLM's matched-budget likelihood bounds remain worse than AR and its stated stride gives `K/M > 1`; SSD-LM is far above break-even at its 1,000-step setting, while its equal-NFE comparison has worse generated PPL; FS-DFM's low-step result is against DFM, not AR. This does not support KILL because it is a bounded literature screen, not proof that no design can qualify. CONTINUE-TO-SCREEN is a possible later decision, but is not compelled by these sources before the team fixes the Tensor64 screen's budget and quality metric. The note identifies the missing matched comparison and specifies that the screen budget and quality metric still need to be chosen.

