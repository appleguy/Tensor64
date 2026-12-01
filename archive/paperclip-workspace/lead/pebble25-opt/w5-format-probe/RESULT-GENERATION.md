# Pebble-25M: what the quantisation does to tokens, not to KL

Bead `b-v2qma` · seat `tensor64-lead` · 2026-11-24 · host CPU only (no GPU, console,
SC64, admission, ROM, timing or N64 claim). Pinned checkpoint `6bf534a8…88188038`.

`PEBBLE25_W5_FIDELITY.json` ranked the widths by teacher-forced KL. That is the right
fidelity metric and a useless decision metric: nobody can price "3.89e-2 bits". This is
the companion measurement — the same four widths, the same checkpoint, scored on what
actually comes out of the sampler.

## Two measurements, kept apart on purpose

**Prefix-matched** (the sound one): every width is scored on the *same* 24-token
sequence per prompt — the prompt plus FP32's own greedy continuation. Every position
therefore shares one prefix, so distributions are comparable. 8 prompts × 24 positions
= **192 aligned positions**.

**Free-running** (the trajectory one): each width decodes its own 24 tokens. Only
*positions* are comparable here. After the first divergence the two models are
conditioned on different prefixes, so a KL computed past that point measures the prefix,
not the quantisation. My first version of this probe made exactly that mistake and
produced a mean of ~14 KL bits at divergence steps against an anchor value of 0.0089;
that number is withdrawn in the receipt under `withdrawn`.

## Prefix-matched result (192 positions, 8 prompts)

| width | mean KL | max KL | top-1 match | lost of 192 | KL vs W6 | top-1 loss vs W6 |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 0 | 0 | 192/192 | 0 | — | — |
| W8 | 6.870e-4 | 4.36e-3 | **190/192 (0.990)** | 2 | 0.063× | 0.18× |
| W6 | 1.0867e-2 | 5.94e-2 | **181/192 (0.943)** | 11 | 1× | 1× |
| **W5** | **5.3529e-2** | **7.46e-1** | **171/192 (0.891)** | **21** | **4.93×** | **1.91×** |
| W4 | 2.2102e-1 | 2.022 | **149/192 (0.776)** | 43 | 20.3× | 3.91× |

Anchors reproduced exactly on the anchor-prompt subset (48 positions): W8 5.88123e-4,
W6 8.883069e-3, W4 1.64880615e-1 — same digits as the published values, so this panel is
the same measurement extended, not a new one.

**The two metrics disagree about how bad W5 is, and the disagreement is the finding.**
W5 costs 4.93× W6's KL but only 1.91× W6's top-1 loss. KL is sensitive to the tail of the
distribution; the sampler only reads the argmax. If the acceptance criterion is ever
priced on "did the model pick the same token", W5 is closer to W6 than the KL curve
implies. If it is priced on distributional distance, it is not.

## Free-running result (8 prompts × 24 tokens)

| width | exact sequences | token agreement | median first divergence | divergence steps |
|---|---:|---:|---:|---:|
| FP32 | 8/8 | 192/192 | 24 (none) | 0 |
| W8 | 6/8 | 151/192 (78.6 %) | 24 (none) | 41 |
| W6 | 1/8 | 81/192 (42.2 %) | **7.5** | 111 |
| W5 | 0/8 | 51/192 (26.6 %) | **4.0** | 141 |
| W4 | 0/8 | 23/192 (12.0 %) | **2.0** | 169 |

Greedy decoding amplifies a single 9 % argmax flip into a different sentence within a few
tokens: W5 agrees on 89.1 % of individual choices yet is never the same 24-token sequence.
**This is a reproducibility statement, not a quality statement.** A trajectory divergence
means "the sampler is not bit-reproducible at this width", which matters for cache-resume
and cross-build gates, and says nothing about whether the text is worse.

## Where the divergence happens is more informative than how often

At the first divergence step the prefix is still shared, so two diagnostics are legitimate
there — and they separate W5 from W4 cleanly:

| width | FP32 top-1 margin at that step | rank of FP32's token under the width | worst rank |
|---|---|---|---:|
| W8 | 0.008, 0.002 (2/2 < 0.25) | 2, 2 | 2 |
| W6 | 6/7 < 0.25 | 2,3,2,2,2,2,2 | 3 |
| **W5** | **6/8 < 0.25** | **3,3,2,3,4,2,2,2** | **4** |
| W4 | 3/8 < 0.25 | 4,2,2,4,2,**14**,4,5 | **14** |

* **W5 does not lose FP32's token.** It never ranks it below 4th out of 2048, and in 6 of 8
  cases the original choice was a coin flip (margin < 0.25 logit units). W5 is reordering
  near-ties, which is the benign form of quantisation damage.
* **W4 does lose it.** One case puts FP32's own token 14th, and 5 of 8 first divergences
  happen where FP32 had a comfortable margin (up to 1.09). That is confident-choice recall
  being damaged, and it is the qualitative break, not just a bigger KL.
* W5 is honest to the small sample: 2 of its 8 divergences were *not* coin flips
  (margins 0.549 and 0.385) — still rank-2 swaps, but not ties.

## Limits

* 8 prompts, 192 aligned positions, 24 tokens per prompt, greedy, single seed, CPU. The
  six "fresh" prompts are declared in the script before the first run and were never used
  for GPTQ calibration or anchor scoring — uncontaminated, but **not blind held-out**.
* First-divergence diagnostics are **8 observations per width**. Enough to separate W5
  from W4 in kind (max rank 4 vs 14, 6/8 coin flips vs 3/8), not enough to quote a rate.
* No human or task-quality judgement was made and none should be inferred from the token
  text. Top-1 agreement is a proxy, not accuracy.
* Quantiser is the Web lane's GPTQ group64 with 5 bits admitted in a vendored copy; that
  one admission is the only change (source and patched SHAs in the receipt).

## Files

```
w5-format-probe/pebble25_generation_probe.py     # this measurement
w5-format-probe/PEBBLE25_GENERATION_DIVERGENCE.json  # receipt: summary, per-case, guards
w5-format-probe/PEBBLE25_GENERATION_LOGITS.npz   # raw logit rows (matched/ and free/ per case)
```

Run (interpreter with torch is the runtime default), 180.6 s host CPU:

```
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 pebble25_generation_probe.py \
    --out PEBBLE25_GENERATION_DIVERGENCE.json --npz PEBBLE25_GENERATION_LOGITS.npz
```

Guards, both enforced by exit 1: FP32 row must be KL 0.0 / 192-of-192, and the anchor
subset must reproduce the published W8/W6/W4 evaluation KL to <1e-3 relative. The
`npz` is raw evidence; the `matched/` rows are the comparable ones, the `free/` rows are
per-width trajectories and are not cross-comparable past divergence.
