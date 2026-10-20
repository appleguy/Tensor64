# R2-KD blind grading summary (written by t64-codesign from the grader's reply; harness blocked its own write)
Ranking: R2 > R1 > R3 > R4.
Fact-check tally (5 core claims each, HELD/WRONG): R1 5/0, R2 5/0, R3 5/0, R4 2/3 (teacher-size "law" from a CIFAR-100 classification
paper; per-loop supervision source is an image-diffusion paper with no KD; RTX 4090/3090 throughput ~2x too high).
Extra checks (outside tally): R4 Qwen3.5 vocab wrong (248,320 not 152k), BabyLM track misdescribed, unmaintained torchtune called
active; R1 minor: calls Qwen3.5-0.8B MoE.
Best per question: R2 on Q1-Q5 and the ranked recommendations; R1 runner-up on most; R3 runner-up on Q2 (found TAID 70M).
Completion: R2 notes an earlier interrupted attempt; R3 unresolved citation markers (many claims without URL); R4 Google-Doc
formatting damage.
