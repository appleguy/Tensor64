Incomplete: pass 16; exact SeqKD/SFT serialization clarified; focused template test unavailable (`tokenizers` missing); corpus remains 92 normalized URLs, 1 failed open.
Decision: text-answer SFT is confirmed as the implementable path: teacher output text is retokenized and student-native final EOS is supervised; soft-target KD is not demonstrated by this pipeline.
Limits: 1,593 common-valid rows require both teacher filters, so coverage is selected; exact artifact/template/stop linkage, per-arm prefilter rates, and evalq95 refs/scorer remain unknown; no teacher/default or vocab freeze.
Integration: M1 submitted and reply read; loop-quality tests 10/10 pass; Beads t-train.10.6/b-tox.2 and peer-mail handoffs updated; fixed95 paired-seed CI/±5pp gate unchanged; M2 not fired.
Pass 15 commit 1c911a2a; Pass 16 content commit 2d1b407f; prior passes f4c3c2b5/f8d4c437. Next-difficulty: 4.5; resume on artifact linkage, pass-rate outputs, refs/scorer, or useful primary-source lead.
