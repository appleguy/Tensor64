# SLM trial review and coordination — Pebble / SimpleStories / Supra (b-9jicq)

Written 2026-11-21 by `tensor64-lead` (GC session gcwhs2-372). Inputs: the web research
lane `web-t64-slm-codesign` run folder
`/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-slm-codesign-20261120/`, relayed through the lead.
Nothing here starts training, takes a GPU lease, touches the SC64 or interrupts a Falcon run.

## 1. Review verdict on the delivered research

The deliverable is usable and its central claims hold when re-checked against the cached
artifacts. It is a research screen, not a certification, and the lane says so itself.

**Receipt integrity (independently verified, not taken on report).** `ARTIFACT_SHA256.json`:
109/109 entries match size and SHA-256 as of manifest mtime 2026-11-20T22:13:19.

One caution worth recording: the folder was **being rewritten while the "ready" message
arrived**. At 22:09–22:11 sixteen artifacts (MODEL_SPECS, SCENARIO_MATRIX, TENSOR_INVENTORY,
TRIAL queue inputs, five `.py` files) grew past their manifest sizes, and the manifest itself
was still the 21:35 generation; RESULT.md at that moment still claimed 14 checkpoints /
2,994 tensor records. By 22:13 the manifest and RESULT.md had been regenerated and both now say
15 checkpoints / 3,063 tensors / 2,202 scenario rows / 19 Pareto rows / 88 sensitivity rows.
So: the numbers are now self-consistent, but any receipt quoted from this folder must record
the manifest mtime, because earlier generations disagree with the current text.

**Spot-checked internal consistency now:** MODEL_SPECS = 15 arms (incl. Pebble-10M-Chat),
TENSOR_INVENTORY = 3,063 rows, SCENARIO_MATRIX = 2,202 rows, PARETO_SCREEN = 19 rows,
SENSITIVITY = 88 rows. Matches RESULT.md:13.

## 2. The Pebble incremental-decode finding, verified at source

The lane's critical claim is correct, and I confirmed it from the cached wrapper rather than
from the prose (`public-code/basically-ai__Pebble-10M__modeling_pebble.py`, 146 lines,
sha `ed773f7b594d`; 10M-Chat identical; both 25M files identical to each other, sha `95ed3db42006`):

- `forward()` accepts `past_key_values` and returns it unchanged (line 117, 138). No KV is created.
- `prepare_inputs_for_generation()` returns full `input_ids` (141–147) with the comment "Mamba
  handles state internally in the mixer" — but `MambaBlock.forward` calls `self.mixer(self.ln(x))`
  (line 87) with **no `inference_params` / persistent state argument**, so no state is carried
  between calls either.
- **Beyond the lane's statement:** `AttentionBlock.forward` builds RoPE from `torch.arange(T)`
  starting at 0 (lines 50–56) with no `cache_position`. So an incremental implementation must add
  attention KV **and** a correct position offset, not just a Mamba2 state. Two of the eight
  blocks are `AttentionBlock` (layout `i % 4 < 3`), so the KV64 numbers in the audit table are
  real work: 196,608 B (10M) / 311,296 B (25M) per 64 positions.
- `attention_mask` is accepted by `forward` and **never used** (117–119). Batched/padded
  generation — which a blind panel wants — is silently wrong, not merely slow. The reference
  implementation must add masking, or every panel must run batch size 1.

Consequence for ranking: every Pebble row (0.434 s/token 10M W8, 1.275 s/token 25M W8) is a
**steady-state incremental-decode projection for a runtime that does not exist yet**. It is not
a property of the published checkpoint. That is the single most important correction in this
round and it should stay attached to those rows wherever they are quoted.

## 3. The SimpleStories EOS conflict, verified end to end

The lane's smoke finding reproduces from the cached artifacts, without running a model:

- `public-metadata/SimpleStories__SimpleStories-V2-{5M,11M}__config.json` → `eos_token_id: 2`,
  `bos_token_id: 1`; `generation_config.json` → `eos_token_id: 2`.
- `tokenizer.json` added tokens: `0 = [UNK]`, `1 = [EOS]`; token id `2` is the literal `!`
  (`special_tokens_map.json` / `tokenizer_config.json` both say `eos_token = [EOS]`,
  `pad_token = [UNK]`).

So default `generate()` stops at an exclamation mark and reports it as EOS. Correcting it to the
tokenizer's ID 1 changes 5M from 8/48/3 to 64/64/64 generated tokens on the same prompts.

**Harness artifact landed to prevent a repeat** (this is the concrete fix the owner asked for):
`/Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/lead/slm/eos_contract.py` +
`EOS-CONTRACT.json`. It resolves, per arm and from cached files only, the declared EOS vs the
tokenizer's real EOS and marks each arm `OK` / `CONFLICT` / `UNVERIFIED`. Current result:

| status | count | arms |
|---|---:|---|
| CONFLICT | 2 | SimpleStories V2-5M, V2-11M (declared 2, tokenizer `[EOS]`=1) |
| UNVERIFIED | 13 | everything else — tokenizer artifacts never cached, so the id must be resolved before any generation run |
| OK | 0 | — |

Two further facts the table exposes, both harness-relevant: **all four Pebble configs declare no
`eos_token_id` at all** (generation runs to the token cap and never reports EOS unless set), and
Mantis-50M declares `0`, Ethoric-10M `1`, Whiff-mamba2 `6` — three mutually different conventions
across arms that would be ranked against each other. Rule for the trial harness: always pass
`eos_token_id` from the real tokenizer, and name the override in the receipt.

## 4. Host and environment truth (measured now, not assumed)

- Mac Pro: torch venvs exist (`t64-mac-probe`, `t64-monad-ref-20261116` = torch 2.15.0, MPS true).
  **No `mamba_ssm` and no `causal_conv1d` in any of the 44 venvs** → the published Pebble wrapper
  cannot even be imported here without a CUDA/MPS build of both.
- flux: `/home/tech/t64/.venv` → torch 2.14.1+cu130, `torch.cuda.is_available() = True`;
  `mamba_ssm` and `causal_conv1d` **absent**; that venv has **no `pip`** binary; no `nvcc` on PATH.
  `nvidia-smi`: 3090 24 GB at 0 MiB (idle), 3070 7.2 GB held by `llama-server` (flux-qwen).
- SC64 supervisor lock `/tmp/tensor64-sc64-supervisor.lock`: **free**, no capture running.
- No Falcon or Tensor64 python job running on the Mac; the 3090 idles.

Implication: the CPU-exactness work (operator reference, incremental vs full-prefix parity on
synthetic weights) needs **no** CUDA and can start now on the Mac with `t64-monad-ref-20261116`.
The *checkpoint* parity and the blind quality panel both need the real weights and a
`mamba-ssm`/`causal-conv1d` build — that is the first genuine blocker, and it needs a decision
(compile on flux against torch 2.14.1+cu130, or a prebuilt wheel matching that CUDA, or run the
source model on the Mac via MPS if the kernels build there).

## 5. Gate plan and owners (b-9jicq)

| Gate | What | Owner chosen | State now |
|---|---|---|---|
| T64-SLM-00 | pin source/tokenizer/checkpoint/harness | `tensor64-lead` | **done except the EOS/arm contract**, which is now landed; remaining: pin the per-arm token id once tokenizers are cached |
| T64-SLM-N | incremental Mamba2 + attention-KV reference and full-output parity | `tensor64-lead` for the CPU reference; GPU/source-model parity needs an admitted lane | **not started**; env blocker above |
| T64-SLM-Q | blind held-out quality panel on original checkpoints | an **authorized evaluator**, not this seat; T-34 private frozen G1(b) panel only with that evaluator, G2-B panels stay UNCLEAN | blocked on owner authorization |
| T64-SLM-K | per-operator precision, RSP pack, W8/W4 sensitivity | `t64-codesign`, after N and Q | waiting on prerequisites |
| T64-SLM-H | physical end-to-end on SC64 | `t64-hardware`, exclusive SC64 session by admission | waiting on K |

Ordering I will enforce: reference parity on **base and chat separately** before any
speed comparison; quality panel blind and on original checkpoints before quantization; quant and
physical only after both. Hard stops from TRIAL_QUEUE.json stay in force (no unapproved GPU
lease, no console without sc64_session, no stopping the Falcon quant, no shared calibration writes).

## 6. Next actions (mine, in order)

1. Write the CPU reference scaffold: pure-PyTorch Mamba2 recurrence + MHA/RoPE with explicit
   position offsets + masking, in both full-prefix and incremental modes, with a parity test on
   synthetic weights (this needs no weights, no CUDA and no mamba_ssm).
2. Ask the owner for the one decision the work cannot proceed past: which route to a
   `mamba-ssm`/`causal-conv1d` build (flux compile vs Mac MPS), and who the authorized evaluator
   for the T-34 private frozen panel is.
3. Only then the checkpoint parity and the blind panel, through a resource-queue admission.

Next-difficulty: 3.5 (two-part: a careful operator reference with a real parity obligation, plus
one blocked decision that is not mine to take).
