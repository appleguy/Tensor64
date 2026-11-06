# G2-A sampler decision

Authority: [SCO-864 (Tensor64 major thread)](https://mac.local/SCO/issues/SCO-864), decision-card revision 11 and updated plan-nov30. This is a Lead engineering decision, not a new owner rule.

SCO-868 completed 960 HOST / UNCLEAN outputs across 48 cells. No arm reached 10/20 coherence. A2/raw repetition factor 1.3 reached 7/20 [3,11], versus greedy 0/20; severe repetition fell from 20/20 to 0/20. That arm still had 14/20 outputs with material factual errors. CE reached 0/20 and KD 1/20. Intervals overlap; superiority is unproven. G2 remains FAIL and G2-B training changes remain necessary.

Select provisional deterministic factor 1.3: divide seen positive logits by 1.3, multiply seen negative logits by 1.3, then greedy argmax with lowest-ID ties. Apply once per distinct token seen anywhere in the prompt and response prefix. At 16K the seen bitset is 2,048 B. No RNG, n-gram mask, temperature or sort. Full-response state does not evict with context. Raw prompts apply only to the legacy diagnostic checkpoints; G2-B uses its frozen training template. Context remains separately bound at the 256 target. Token caps are 128 for G1(a) throughput and 64 for convention answers; cap hits do not count as EOS. EOS follows the bound tokenizer.

SCO-872 v0 uses additive penalties over 64 tokens. Its 144.7 ms combined-path estimate neither implements nor measures this selection. [T-75 (selected sampler reference)](https://mac.local/T/issues/T-75) owns the C reference and independent numerical oracle, including int32 extremes and rational-versus-float boundary differences. Decoder integration and physical timing follow after review; no trajectory parity or physical-cost claim is made here.

[T-57 (evaluation bindings)](https://mac.local/T/issues/T-57) owns the R1 amendment: one distinct deterministic primary trajectory per prompt/checkpoint, with five stochastic seeds marked inapplicable. Preserve the >=10/20 threshold, both training seeds, hard greedy severe-repetition secondary and every other prereg gate. No tuning on the frozen gate panel.

Hash-verified source evidence:

- Report c7b15369b7ef: `/Volumes/NVM/Paperclip/workspaces/tensor64/g2a_decoding/REPORT.md`.
- Results c0b8f1d6f61e and receipt e59b82c5d2df: `/Volumes/NVM/Tensor64-Private/g2a_decoding/`.
- Actual host penalty: `g2a_generate_v5.py`, lines 204-210 in the report directory.

Limits: exploratory prompts, one blinded reader, no multiplicity correction, unequal checkpoint architectures/training exposure and no clean-data claim. G1 remains unaccepted and G3 unproven. No GPU, console or spending action was taken for this decision. Retain this note as decision history; future decisions supersede it explicitly on SCO-864.
