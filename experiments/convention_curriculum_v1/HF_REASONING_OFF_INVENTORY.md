# Offline inventory: locally cached reasoning-off teachers

Script: hf_reasoning_off_inventory.py

The scanner reads only Hugging Face snapshot metadata and GGUF headers. It
does not download models, invoke inference, read weight tensors, or use a GPU.

## Mac Pro

From this directory:

    python3 hf_reasoning_off_inventory.py --cache /Users/tech/.cache/huggingface/hub --cache /Volumes/NVM/.cache/huggingface/hub --only-off --json-out /Volumes/NVM/Tensor64-Private/working/hf_reasoning_off_20261030_mac.json

## WRX80 PowerShell 7

The same script is staged at F:\Tensor64-TeacherEval\hf_reasoning_off_inventory.py.

    python F:\Tensor64-TeacherEval\hf_reasoning_off_inventory.py --cache "$HOME\.cache\huggingface\hub" --gguf-root E:\z-models --gguf-root E:\LM-Studio-Models --gguf-root F:\Tensor64-TeacherEval\models --only-off --json-out F:\Tensor64-TeacherEval\reasoning_inventory_20261030_win.json

Remove --only-off for the full inventory.

## Classification and limitations

- switch_in_local_template: actual local chat template or GGUF
  tokenizer.chat_template has an enable_thinking=false branch. It does
  not establish that the runtime honors the setting.
- switch_documented_family: official Qwen3.5/3.8 or Nemotron 3.5 family
  documentation supports the mode, but local template evidence is missing.
- reasoning_only: LFM2.5-24B-A2B or LFM2.5-8B-A1B instruction releases.
  Forcing a close-think token is not a publisher-supported off switch.
- base_not_candidate: Base checkpoint, excluded from instruction-teacher
  selection. Base still can serve a language-model distillation control.
- unknown: no evidence. Some instruct models simply respond directly
  without exposing a reasoning switch.
- not_text_teacher: unsuitable embedding/vision model.

An actual capability check needs pinned model/template identity, a real
request with enable_thinking=false, nonempty final answer, stop completion
and no reasoning content. Local file size does not prove GPU memory fit.

## First inventory on 2026-10-30

Mac Pro: 35 model/revision entries across two cache roots, 6 explicit local
template switches and 3 vendor-documented family candidates.

WRX80: 25 entries across six HF repositories and separately stored GGUF
model groups, 6 local GGUF template switches and 1 family-documented candidate.

Notable local community weights:
- Qwen3.8-27B Q4_K_XL: 16.35 GiB; local template switch
- Gemma 4 31B IT QAT Q4: 16.44 GiB; local template switch
- Nemotron 3.5 Lightning 30B A3B IQ4_NL: 19.78 GiB; documented mode,
  independently used successfully during the previous GPU1 study
- LFM2.5-24B-A2B Q6_K: 19.70 GiB; reasoning-only

These are candidate labels, not model quality rankings.

CPU-only regression tests:

    python3 -m unittest -v test_hf_reasoning_off_inventory.py
