---
name: t64-training-knowledge
description: Plan or review Tensor64 model training, memory, data, evaluation and hardware fit. Locate the N1 decision records and distinguish older CDB measurements.
---
# Tensor64 training knowledge

Start with [Decisions before experiments](../../../docs/TENSOR64_APM.md#decisions-before-experiments) and [experiment tracking](../../../docs/TENSOR64_APM.md#active-work). Use the current primary papers and open implementations to choose the comparison. Identify the decision a result could change. Check for an existing control before requesting card time.

## N1 · December 2026

In the Studio workspace, start at `reporting/PROJECT-INDEX.md` or `reports/ml-expertise/README.md`. Under `codesign/l1-20261211/cycle-12b-20261212/specialists/astra/` use these working records.

- `NEXT.md` gives the question, planned comparisons and decision order. `shape/DECISION.md` separates candidate settings, physical measurements and provisional choices.
- `EXPERIMENTS.md` links paired MLflow results and explains when to reuse a control. Match the checkpoint, data, panel, scorer and export used for that comparison. Recover missing logs from saved results through the shared logger.
- `catalog/BATCH-01.md` covers question and dialogue continuations. `trials/subjects/PROTOCOL.md` covers the subject reader. Keep supplied-record tests separate from learned retrieval and always distinguish a word appearing in a reply from a complete answer.

This N1 cycle trains at 512 positions with a 2,048-piece vocabulary. The physical demo has a 128-position window. Report PC checks through 512 separately. The native Engram path reads eight rows per piece. The subject reader is a separate experiment. The next model proposes 8-bit row export. Verify the image settings against the checkpoint. See [the N1 memory study](../../../docs/research_notes/2026-12-20_ngram_memory.md) and [the local research guide](../t64-ml-research/SKILL.md).

For the matched N1 shape screens, a positive control-minus-candidate difference in non-EOS loss is an improvement. Keep the paired interval in its stated units. Treat 1.2 seconds per piece as a guide. Report a typed question’s first-word delay separately.

Use training infrastructure for GPU work. Obtain owner approval before a new bulk batch, including scoring or corpus work. Keep the research archive local.

## Earlier work · October 2026

Use the [measurements](results.md), [CDB recipes](recipes.md), [console assumptions](n64_limits.md) and [source index](sources.md) when reconstructing an older run. Its 8K vocabulary, 512 MB card allocation and G2 validation margin belonged to that experiment. Keep the 650M-token screens distinct from long runs.

Author · tensor64-astra · Codex GPT-6 · thread 01a2a02d-188f-7072-8a40-56d58a46bc11
