# Paperclip follow-through: Tensor64 Markdown Renderer

Owner directive, 2026-11-03: Assign meaningful work to the **existing** Paperclip Tensor64 Lead and Tensor64 Runtime agents, and verify the renderer actually works. Do not create a new Paperclip mission, project, lead, or agent.

## Current verified baseline (HOST, not physical N64)

- Renderer implementation: `Markdown-Renderer/`, initial Git commit `e48a31f0`.
- Native C tests passed, Python integration 10/10 passed, Clang ASan/UBSan test passed.
- `make demo`: 1920×1080 PNG with 707 glyphs and 23 lines, zero clipped runs and no overflow; image SHA256 matched the committed `samples/reference-1920x1080.png`.
- `./build/t64-md-preview --input samples/showcase.md --output build/rerun.png --repeat 200`: 1.285 ms per frame in one Mac Pro run, with host clearing/layout/rasterization but without PNG output time.
- MIPS cross-objects: .text 12,568 bytes, .rodata 86,107 bytes, .bss 3,100 bytes. **Cross-compiled objects only, not an N64 ROM or N64 latency result.**
- Font strategy and hard scope: pre-baked FreeType-hinted 4-bit MCUFont English glyphs, seven styles/sizes, no localization, no runtime TrueType parser or shaping; host RGB888 first, actual N64 backend later.
- Review `README.md`, `PROJECT_RULES.md`, `ENGINE_SELECTION.md`, `MEASUREMENTS.md`, `renderer.[ch]`, `markdown.c`, and tests.

## Tensor64 Lead ownership

Act as product/integration owner, not a second implementer of the Runtime agent's C edits. Read the actual output PNG, compare source Markdown to visible rendering, and identify concrete quality/functionality bugs. Cover real Tensor64 response examples: headings, code, tables, lists, long words, overflow, escaping, inline styles, smart punctuation, and useful error reporting. Own product acceptance, documentation, license audit and integration/handoff decisions in this folder.

Coordinate with Runtime agent's separate Paperclip issue. Verify its fixes and test receipts, avoid overlapping edits, and commit only your own paths to shared `main`. Avoid font regeneration unless necessary and licensed. Record any nontrivial visual quality compromise with a screenshot/fixture and an explicit user tradeoff when a decision is needed.

## Tensor64 Runtime ownership

Own actual code/runtime quality in `renderer.c`, `markdown.c`, `renderer.h`, `tests/`, `host/` and optional simple English glyph assets. Execute native tests, sanitizers, high-resolution demos, batch benchmark, and MIPS object cross-compilation. Investigate worst-case inline parsing complexity (many unmatched `[` can cause repeated lookahead), bad UTF-8, overlong blocks/words, negative/overflow coordinates, tables, clipping, line-width/kerning consistency, and repeated render stability. Fix reproduced defects with narrow regression tests. Maintain a small, C99-only portable runtime and keep host-specific PNG code separate.

Do **not** burn physical SC64 time, trigger GPUs, restart providers, or assume a future N64 display mode. If physical console work becomes genuinely needed, respect the lock and ask for the appropriate owner decision. The goal is compact high-quality English output and robust reusable APIs.

## Shared operational rules

- Live repo is `/Volumes/NVM/AI_Coding_Projects/Tensor64`, canonical shared `main`, no new branches/worktrees.
- Stage only `Markdown-Renderer/` paths; do not reset/stash/push unrelated outstanding commits.
- Respect other active agents, especially Tensor64 GPU training and RDRAM work. No host-wide installs.
- Report PASS/FAIL with exact command, stdout/exit code, commit id, image dimensions and path, measured resource size/time, and any remaining constraints.
- A ready/assigned Paperclip issue alone is **not** proof of execution. Verify a heartbeat/run receipt before claiming the agent worked.
- If renderer already meets a requirement, avoid duplicate work; spend effort on a falsifiable bug or an integration test, not ceremony.
