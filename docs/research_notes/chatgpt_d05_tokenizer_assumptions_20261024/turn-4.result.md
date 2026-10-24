# Turn 4: Tensor64 tokenizer/P1 audit and native CPU integration

**Decision:** Keep 16K conditional, with 12K and frozen 8K alternatives. No tokenizer/teacher freeze, repository edits or commits.

**Review correction:** Turn 3's 0.15-versus-0.47 counterexample is a deliberately naïve hybrid, **not** an observed defect in every Tensor64 P1 path. The repository has distinct legacy expansion, canonical teacher replay and conditional top-k cache producers, plus a conservative absolute-probability accountant. The existing Q16 exporter/scorer and Gemma SentencePiece P1 adapter now exist, superseding older “missing” notes; this does not prove a quality trial ran.

**Completed next step:** Reviewed the real source at observed HEAD `9e958bcf9eb048c8404e5f8fac3de4e8342dd15a` and wrote a task-local source audit, synthetic integration script and atomic JSON receipt. **8 checks passed** using actual available CPU functions plus explicitly labelled static checks of Torch-dependent code. For toy BPE `ab`, canonical replay correctly returns student boundary indices **[-1, 1]**, marking the internal student boundary as unaligned; the absolute-mass accountant preserves unknown tail 0.25 and rejects unaligned rows. Q16 exact-once verification passes for a toy 257-target document split **256+1**, and rejects duplicate windows.

**Important limitation:** The Mac's available Python lacks PyTorch; the first full integration attempt stopped on import. We installed nothing and did **not** execute the Torch P1 or KD forward paths. No weights, private data, other hosts, GPUs or N64 accessed. The updated script, receipt and full audit clearly distinguish native CPU results from AST/source inspection.

**Artifacts, all outside repository:**
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-4.source_audit_v1.md` (full analysis and freeze addendum)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-4.synthetic_integration.py` (CPU-native partial integration)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-4.integration_receipt.json` (8 checks and source SHA-256)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-4.result.md` (this short handoff)

**Next valuable step:** Draft the new byte-matched cross-vocabulary scorer contract; with an authorized existing Torch environment, test conditional versus absolute tail mass using the actual P1 producer. Paired 8K/12K/16K student-quality and N64 performance evidence remain missing.

STATUS: CONTINUE
