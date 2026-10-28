---
slice: OPR.99.0.3.2
candidate_sha: 1ee6b6fdd1c26ab3ec8010187779c9b7c9921820
artifact_type: rev1-r1
verdict: CLEAR
money_evidence: Three B/K cells, body PI, the N_emit threshold, and all-position
  head arithmetic agree with the proposal formulas.
evidences:
  - "2"
self_check: I independently recomputed B16/K2, B16/K4, and B32/K8, and checked
  the head and clean-pass terms against the recovered proposal.
---

# Independent review: BD-16K analytic cost screen

**Verdict:** CLEAR for slice 02 proof-contract item 2. The checked arithmetic matches the stated inputs and formulas. This is not a finding of physical viability, quality, or runtime correctness.

**Target:** `docs/research_notes/diffusion/diffusion_text_lm_cost_model_v1.md`, candidate commit `1ee6b6fdd1c26ab3ec8010187779c9b7c9921820`, BD-16K addendum, lines 64–92. The target file is unchanged at the reviewed checkout. No model, GPU, console, or test run was used.

## Independent recomputation

Using `d=512`, `F=1,024`, `L=8`, `P=128`, `r=128`, and `V=16,384`:

- `4d²+3dF = 2,621,440`; the body term per position is `L(4d²+3dF) = 20,971,520` MACs.
- The attention term is `2LB(P+B)d`: `18,874,368` MACs at `B=16`, `41,943,040` at `B=32`.
- The input lift and output head together are `B(2dr+Vr) = 2,228,224B` MACs.

| B | K | C_den(B) | C_clean(B) | Recomputed total / B | Table |
|---:|---:|---:|---:|---:|---:|
| 16 | 2 | 390,070,272 | 355,467,264 | `(2×390,070,272 + 355,467,264)/16 = 70,975,488` | 70,975,488 |
| 16 | 4 | 390,070,272 | 355,467,264 | `(4×390,070,272 + 355,467,264)/16 = 119,734,272` | 119,734,272 |
| 32 | 8 | 784,334,848 | 715,128,832 | `(8×784,334,848 + 715,128,832)/32 = 218,431,488` | 218,431,488 |

All three cells agree. For B16/K4, body PI bytes also recompute to `5×11,141,120/16 = 3,481,600 B/output`; with the stated pinned-layer body size, `5×9,748,480/16 = 3,046,400 B/output`. Both table entries agree.

For equal diffusion and AR body size, the strict body-only win condition is `(K+1)W_body < N_emit W_body`, hence `N_emit > K+1`. The minimum integer emissions are 6 for B16/K4 and 4, 6, and 10 for B32/K2, K4, and K8; these agree with the addendum. This is only a body-byte condition; the note correctly requires the full PI ledger before claiming a total byte win.

## All-position head accounting

The recovered Pro proposal describes the input path as an embedding row followed by a `Pᵀ` lift costing `65,536 = dr` MACs per position, and the output path as `P_h` plus the vocabulary projection costing `2,162,688 = dr+Vr` MACs per position (`turn-003.reply.md`, lines 737–746). Its loop embeds all block tokens on each denoise pass and runs the vocabulary head for positions required by selection; the final clean body pass embeds finalized tokens but omits the output head (lines 1216–1222).

Thus the all-position denoise equation’s `2Bdr+B Vr` is consistent with input lift `Bdr` plus output head `B(dr+Vr)`. The clean pass keeps the input lift and removes the output head, so subtracting `B(dr+Vr)` is consistent. The B16/K4 table’s `B×K=64` position evaluations and `64×16,384×4 = 4,194,304 B` int32 logit-output ceiling also agree. The proposal describes both mappings conceptually; the absent frozen graph/checkpoint still prevents implementation-level confirmation. Keeping these quantities labeled ANALYTIC is correct.

No numerical correction is required for the reviewed cells, body-byte threshold, or all-position head accounting. The existing caveat about the unfrozen graph and unmeasured complete schedule remains material and is stated in the note.
