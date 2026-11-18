# Ling vs Nemotron: retained generation finish audit

**Ling ended more often and gave shorter answers on this saved slice. That
does not establish higher answer quality or justify switching KD teachers.**

The [aggregate receipt](finish_receipt.json) binds the two saved output files
plus the blind packet and key by SHA-256. It rejects duplicate IDs, mismatched
prompts, and any answer not equal to the corresponding retained source answer.
198 Ling and 199 Nemotron records yield 197 exact pairs. None of the three
unmatched records was counted. The expected blind verdict file is absent
from the retained packet; there is no blind rating here.

| Retained matched slice | Ling reported EOS | Nemotron reported EOS | Ling minus Nemotron |
|---|---:|---:|---:|
| All pairs | 171/197 (86.8%) | 155/197 (78.7%) | +8.1 pp |
| Reference present | 31/45 | 22/45 | +20.0 pp |
| No reference | 140/152 | 133/152 | +4.6 pp |

Across all pairs, 18 change from Nemotron limit to Ling EOS and 2 go the other
way. The paired item-bootstrap percentile interval is +4.1 to +12.7 pp for
this saved slice; it does not cover runtime, checkpoint, quantization,
generation setting or training-seed uncertainty. Median answer length after
edge stripping is 347 vs 523 UTF-8 bytes (Ling vs Nemotron). All pairs include
logged thinking tokens in both arms. The archived `finish` labels are
treated as observations, not independent proof of matched stop IDs, caps or
server policy. This is not the 391-reference BPB panel; the 45 reference rows
in this packet are not scored here.

**Decision:** Keep Ling as a candidate, not a default. Its stopping signal
is strong enough not to dismiss it on the three early examples. The next
useful comparison is a source-bound blind correctness/completeness result
on the referenced slice, plus matched template, EOT/cap and reference-BPB
evidence before any switch or new KD run. Even a teacher win needs a
matched D640 student outcome against plain CE; no new model run was needed
for this audit.

Run locally with the retained private packet:

```sh
python3 experiments/teacher_transfer_v1/ling_nemotron_quality_20261116/audit.py \
  /Volumes/NVM/Tensor64-Private/working/teacher_quality_ling_vs_nemotron_20261116
```
