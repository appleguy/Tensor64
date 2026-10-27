# Dory 1.0 4B (MXFP8) as a teacher candidate, NeMo Gym, first measurements

Written 2026-10-27 by t64-codesign for the owner's ask (exact words: row O42 of `archive-historical-2026-10-27/2026-10-25_codesign_owner_asks_exact_v1.md`). Status: all planned CPU runs done (2-loop panel, 1/2/4-loop subset, subset-vocabulary transplant); GPU speed and healing not run. Evidence: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/dory/`. Code: `experiments/dory_ref/dory_ref.py`. Weights: `/Volumes/NVM/AI_Agent_Runtime/models/nvidia-dory1.0-4b-mxfp8` (4,750,755,304 bytes, SHA-256 matches the Hub value 2dd3ff96...e2c8e).

## 1. What the model is (source: the Hub card, fetched 2026-10-27; Hub revision bba10abb, last modified 2026-10-26)
- NVIDIA "Nemotron Labs Dory 1.0", 4B parameters, looped (latent-recurrent) normalized-GPT. Layer stack in physical sublayers (each attention or MLP counts as one): 16 input, 40 shared recurrent, 16 output. The recurrent block is applied 1 to 4 times (card default 2); the input state is re-injected at every loop. Hidden 2560, MLP 7168, 16 query heads, 4 KV heads, head size 256, sliding window 1024 with every fourth attention layer full, vocabulary 131,072, context 256K. Licence OpenMDW-1.1.
- Training per the card: 6T pre-training tokens (NVFP4 for the first ~4.5T, then BF16), 300B context-extension tokens, then multi-environment RL post-training (GRPO via NeMo RL and NeMo Gym). The card links BF16, MXFP8, NVFP4 and a Q5_K_M GGUF. No pre-post-training base checkpoint is listed. So the "FP8 base" in the ask is the MXFP8 build of the post-trained (reasoning-always-on) model; the BF16 link is the same model in BF16.
- MXFP8 here = F8_E4M3 values with one E8M0 (uint8) scale per 32 input columns, W8A16. Quantized: all attention and MLP projection matrices (288 tensors, 3,303,014,400 B of values plus 103,219,200 B of scales). Kept BF16: embeddings (671,088,640 B), output head (671,350,784 B), norm/gate/alpha vectors.
- Card benchmarks are NVIDIA-measured, with NeMo Gym / NeMo Evaluator SDK (second hand from the page: GPQA Diamond 69.19/72.41/72.16 at 1/2/4 loops, IFBench 74.29/77.94/79, SWE-bench Verified 50.3/59.5/61.8). They are vendor numbers; no independent reproduction found. The column mapping of the other models in the card table was not verified.

## 2. Why it matters for Tensor64
- Tokenizer: IDENTICAL to Nemotron-3.5-Lightning base (compared the pinned Lightning tokenizer in the WRX teacher inputs against Dory tokenizer.json: same 131,072 vocabulary entries, same merges, same 1,000 added tokens, 0 id differences). So the rebuilt-16K student fit is the existing Lightning number, 89.12 percent (candidates note), not re-run.
- Fit: 4.75 GB on disk, about 8 GB as BF16, so a 24 GB card holds it with room, unlike the 30B Nemotron that fails the one-card fit.
- Tuned, not base: by the standing stance for tuned teachers (owner row O10, base for the first raw-text trial) Dory is a candidate for the chat-data arm or a matched-family test, not for the raw-text trial. Its raw-text bits per byte measures a tuned model.
- Looped design is close to our elastic-depth looped arm. Weight bytes read per token (layers only, MXFP8 incl. scales): 1 loop 3,408,224,256 B, 2 loops 5,301,682,176 B, 3 loops 7,195,140,096 B, 4 loops 9,088,598,016 B; the recurrent block alone is 1,893,457,920 B (1.76 GiB), reused each loop. Output head adds 671 MB BF16. A model of that size is far above the cartridge budget, so Dory is a teacher or design precedent, not a student.
- Per-loop KV cache (card default) grows with loops; the card offers a last-loop KV mode that keeps one cache per recurrent attention layer.

## 3. Runtime situation (2026-10-27)
- transformers 5.20.2 (shared env) has no `dory` model; the Hub card needs vLLM. vLLM PR 60149 "[Model] Add Dory support" is merged. The card lists Hopper and Blackwell only for the MXFP8 checkpoint; nothing on Ampere, Ada or Apple. llama.cpp support is a separate fork (brianchmielNV/llama.cpp at 98a74c97) and only for the Q5_K_M GGUF.
- Our hosts: Mac M2 Ultra (no vLLM), WRX80 4090/3090 (Ada/Ampere, Windows-native). Neither runs the MXFP8 checkpoint through vLLM. So I wrote a pure PyTorch reference from the vLLM model file (Apache-2.0): exact dequantization of MXFP8 to BF16 at load, BF16 compute. Route label for every number below: "torch DEVICE, BF16 compute, weights exact-dequantized from MXFP8". This is not native FP8 execution and says nothing about FP8 tensor-core speed.
- Correctness evidence: greedy "The capital of France is" continues "Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid." at 2 loops; on a 511-token technical text the loss is 3.656 nats per token at 1 loop and 3.659 at 2 loops (1.27 bits per byte). Not compared against vLLM logits (no reference run exists here), so exactness against the official kernels is UNVERIFIED.

## 4. Measurements
Speed, CPU, 4 threads, nice 10, single run each after a warmup, prompt 256 tokens, 8 generated tokens (noisy):

| loops | prefill tokens/s | decode tokens/s |
|---|---|---|
| 1 | 19.2 | 11.64 |
| 2 | 12.6 | 8.03 |
| 4 | 6.5 | 3.18 |

Panel quality (MEASURED host CPU, same route label, 2 loops, 64 Stage A documents, 1024-byte windows, BOS-first): Dory 0.9756 bits per byte against 0.8259 for Qwen3.5-35B-A3B Base Q4_K_M on the same documents (Dory worse in all five domains; it is a tuned 4B model, so raw-text bits per byte is not its target use). Loops 1 / 2 / 4 on a 16-document subset (87,093 bytes, same route): 0.9960 / 0.9885 / 0.9877 bits per byte, so loops barely change raw-text bits per byte. MPS speed: not run (mac-lead: no Metal window).

## 5. NeMo Gym
- What it is (repo page fetched 2026-10-27): Apache-2.0 library "for evaluating and improving models and agents using environments"; `gym eval run` runs an agent on a dataset and writes rollouts and metrics; models are reached through an OpenAI-compatible base URL (vLLM, hosted APIs); Python 3.13.14 or newer, 8 GB RAM, no GPU for the library itself. Environments include IFBench (AllenAI library, 57 instruction types), IFEval-style instruction following, math with verifier, code (SWE, BigCodeBench, EvalPlus), tool use, structured outputs.
- Fit: our core evaluation is paired shared-byte bits per byte plus public cloze guards, which it does not provide. Where it could help: (a) its IFBench and instruction-following verifiers as a second check for the instruction arm (we have our own constraint checkers: training_material/instruct and the IFEval extension receipt); (b) reproducing the card's teacher numbers on a served Dory, needing a vLLM server on Hopper or Blackwell, which we do not have; (c) RL environments, irrelevant at student scale. Verdict: not worth adopting now; revisit if a Hopper/Blackwell host or a chat-teacher evaluation is approved. No install made.

## 6. Open questions for the owner (defaults stated)
1. Add Dory as a teacher candidate for the chat-data/instruction arm only (default yes, no raw-text-arm use).
2. If wanted for scoring on all 499 + 2,499 documents, which GPU: one WRX 4090 through wrx-lead (needs the reference script on Windows PyTorch/CUDA), default after the current WRX hold.
