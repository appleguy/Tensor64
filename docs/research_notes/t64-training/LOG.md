# t64-training cursor handoff log

2026-10-25 09:55 PDT | Replaced the legacy cursor snapshot with the current B/D state; recorded the pending owner blend selector, t64-data partition gap, Qwen retry report, and GPU/CPU gates in the cursor and ULTRA_DECISION_LEDGER.md.
2026-10-25 09:56 PDT | WRX reports Qwen-only retry after the first guarded stop; selector and item-level gates remain unresolved. S3 was reconfirmed as FAIL; the profile-informed screen remains open.
2026-10-25 10:02 PDT | Recorded owner selection of 80/20 and unclean-score direction; WHEA override is Qwen-only. Source-domain mapping selector and Gemma conversion provenance remain open, so composite, shortlist, Gemma score, and GPU0 profile stay gated as specified.
2026-10-25 10:06 PDT | WRX update: Qwen retry 321/1575, rolling corrected PCIe Event 17 count 11; no hard/fatal WHEA, reset, or guard trigger, and no score receipt. No broader WHEA clearance reported.
2026-10-25 10:06 PDT | `wt.py integrate` rebased the leased branch onto origin/main, then refused because repo AGENTS.md has no `wt-check`; canonical also has unrelated tracked dirt. Preserved all files and branch; integration path sent to zagent-lead for direction.
2026-10-25 10:11 PDT | WRX reports Qwen 381/1575, corrected PCIe Event 17 count 9, no hard event/reset/guard; no receipt. First two cursor commits were cherry-picked to local main per zagent-lead; the branch remains leased until the latest status update is promoted.
2026-10-25 10:12 PDT | WRX update: Qwen 411/1575, corrected PCIe Event 17 count 10; no hard event/reset/guard or score receipt. Gemma and GPU0 remain held.
2026-10-25 10:14 PDT | Verified all three selector-cursor commits on local main and origin/main; rescued the leased worktree to AI_Archive after path/patch checks. Unrelated canonical dirty files remain untouched.
2026-10-25 10:15 PDT | WRX update: Qwen 451/1575, corrected PCIe Event 17 count 10 (GPU1 2, GPU2 8), no hard event/reset/guard or score receipt.
2026-10-25 10:18 PDT | WRX update: Qwen 491/1575 at 10:16:57, corrected PCIe Event 17 count 10 (GPU1 2, GPU2 8), no hard event/reset/guard or receipt; aggregation runs automatically on clean exit.
