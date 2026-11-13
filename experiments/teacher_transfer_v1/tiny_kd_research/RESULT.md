Incomplete: pass 19; 92 normalized opened URLs, 1 failed open; not saturated/M2; first read SYNTHESIS.md Pass 19.
Decision: use text-target SFT as comparison only; sqmix is mixed composition, not teacher identity; no teacher/vocab default or winner; loop CI -1.263pp [-5.684,+2.526] unresolved and not semantic quality.
Evidence: Qwen 1,659/1,676; Nemo 1,597/1,676; common 1,593; 1,494 selected+3,000 replay, 14 omitted; fixed-95 paired seed-cluster gate; optional prompt-population resampling is separate.
Integration: t-train.10.6 / b-tox.2; M1 submitted and prompt-conforming status reply read; no M2/admission/saturation. Gaps: evalq95 refs/scorer, executed teacher lineage, per-seed exposure, valid paired checkpoints.
Check: `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s experiments/teacher_transfer_v1/loop_quality_20261113 -p 'test_paired_seed.py' -v` PASS 4/4; resume when named artifacts arrive; commits 9825dffd, c967e92a; next-difficulty 4.5.
