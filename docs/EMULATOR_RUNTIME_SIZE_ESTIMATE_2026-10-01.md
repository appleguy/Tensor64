# N64 emulator runtime and model-size estimate

**Date:** 2026-10-01  
**Status:** first emulator-based sizing signal; no physical-console claim.

## Model and ROM exercised

- Model: `shortconv_periodic_gqa`, TinyStories-adapted seed 44; 2,002,048 parameters, 8,192-token vocabulary, width 128, six layers, 256-wide FFN, context 128.
- Checkpoint: `eval_outputs/miniature/tinystories-finetune-stage3-lr2e-5/shortconv_periodic_gqa/seed-0044/tokens-39999488/model.safetensors`, SHA-256 `3a44a7707b522723dcea38cad46f203bed876af2c589786013f5d6640f5c5209`.
- Native C/libdragon ROM: `benchmarks/n64/tensor64_prompt_demo.z64`, 3.3 MiB, SHA-256 `c7cd5b4529e3dd1c799bc5a5dce62577e7c83864e3dc4e3094e04efa51fac761`.
- Model pack: symmetric rowwise INT8, 2,073,808 B, SHA-256 `50ac8af3b684dd8f58068c77a75aab8825e1e291e095a459de38dbc19302b173`.
- Ares v1.4.8, native macOS/ARM64, 8 MiB emulated RDRAM and Expansion Pak enabled. The 100-token decode completed from the 4-token prompt `In 1945 Japan`, using top-k 40 / temperature 0.8, CPU INT8 non-readout projections, and direct INT8 RSP vocabulary readout.
- The captured text is story-like but drifts and contradicts itself. The ROM runs; model quality remains weak.

## Guest-counter result

The raw log records 103 decoder forward steps: four prompt-prefill steps and 99 incremental steps for 100 generated tokens. Their combined time is 1,391,504,354 guest CP0 ticks. Top-k selection for the 100 output tokens took another 26,339,234 ticks. At the log's 46.875 MHz guest-counter rate:

- Decode plus selection: **1,417,843,588 ticks**, or **30.247 Ares guest-counter seconds** for 100 generated tokens.
- Average: **0.3025 guest-counter seconds per generated token**, about **3.31 tokens per guest-counter second**.
- The count excludes per-token console redraw, text-display work, application-loop overhead, model loading, and the emulator host's own runtime. It is a compute-path counter estimate, not a measurement of physical N64 wall time.

The result is close to the project's approximate 10-second-per-token target in cycle terms: the current miniature consumes about 3% of that per-token cycle budget. **A naive linear compute-only extrapolation** gives roughly 33 times the current parameter count, or about 66M parameters, at the same guest-counter budget. That is not a viable resident-model target: it ignores shape effects, stack and workspace growth, RSP/CPU balance, cartridge I/O, and whether the emulator's cycle model predicts physical throughput.

## Memory evidence and provisional sizing envelope

The current model pack is about one byte per parameter. With the seed-42 same-shape pack and full decoder, the 4 MiB Ares capture left about 0.75 MiB of system heap after model/state reservations; its 8 MiB capture left about 4.94 MiB. The TinyStories UI capture under 8 MiB requested 2,289,776 B for the live model/state set and reported 4,975,168 B free after decode. These allocator readings omit linked sections and stack, so they are not a complete process peak. See the [4 MiB decoder capture](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-4m-2026-10-01.md), [8 MiB decoder capture](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-8m-2026-10-01.md), and [TinyStories UI smoke](../benchmarks/n64/results/ares-v148-native-macos-arm64-model-decoder-ui-sampled-smoke-tinystories-seed0044-3word-8m-2026-10-01.md).

Provisional implications:

- For a 4 MiB/base-RDRAM target that embeds and keeps all weights resident, the current 2M model already leaves little heap slack. Treat 2M as the demonstrated baseline and require an exact allocation test before growing it.
- For an 8 MiB/Expansion Pak target with resident weights, **about 4M parameters is a plausible first larger-model candidate**. A 5–6M model is a stretch that needs the exact layer shape, activation/KV buffers, linked image, and stack checked in Ares. The 66M compute-only extrapolation is far beyond resident capacity.
- Larger models would need a different memory plan, such as cartridge-SDRAM/SD weight paging. The available storage bandwidth and its access pattern have not been measured in this runtime; do not use it to justify a model size yet.

These are sizing bounds to focus experiments, not an architecture or model-scale decision. Before choosing a larger training target, compare the current checkpoint on suitable story openings and have GPT-6.1 Sol Medium review the runtime/memory evidence and candidate range. Further plain TinyStories continuation remains paused pending that quality evaluation.

## Later SummerCart64 automation

The current host has no attached N64/SummerCart64; the next N64 performance evidence will therefore remain emulator-based. When physical testing begins, SummerCart64's USB link can load ROMs and provide a debug terminal. Its AUX path defines cooperative `Halt` and `Reboot` messages, but the currently running N64 application must listen and reply for `sc64deployer`'s soft-reboot flow to work. Tensor64 does not yet implement that handler. A stuck ROM still needs the physical console reset or a power cycle. A switched outlet could provide recovery from a hard hang, but a reset-line actuator or cooperative SC64 reboot is more convenient for normal iteration; avoid cutting power during an SD write.
