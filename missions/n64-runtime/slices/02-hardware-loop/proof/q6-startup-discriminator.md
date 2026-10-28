---
slice: OPR.99.0.2.2
candidate_sha: 8a395e2d61eb878c9309ed780646ce48f3a12304
artifact_type: adjudication
verdict: NOT-CLEAR
money_evidence: "Host build only: ROM
  ef7fc23e91d8ed73b91a08a67fcbc3a8ba562c738c824f9bee54a2f172eb35e7; no physical
  run or timing result."
self_check: Inspected committed startup stages, final post-build candidate-check
  output, matching ROM/manifest/ELF/map and exact private receipt. The only
  observed overlay hash drift was a temporary .strtab basename; physical
  behavior remains unverified.
---

# Q6 startup discriminator candidate

## Candidate

- Candidate commit: `8a395e2d61eb878c9309ed780646ce48f3a12304` (implementation source `a611e4a294bc9970bbc892eeaea4bc1c1e78da24`).
- Private host-only bundle: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-32x512-startup-discriminator-hostonly-v1/`.
- ROM: `candidate.z64`, 229,376 bytes, SHA-256 `ef7fc23e91d8ed73b91a08a67fcbc3a8ba562c738c824f9bee54a2f172eb35e7`.
- ELF SHA-256 `46e9261854277446b4ce971e47b0345729549d15db0391a87316e7ac1f58ff4f`; map SHA-256 `a6763732fd77ebc53f328e594bf8e66316bb1c155c2e837742ff6e0a2dda5cc9`.
- Manifest SHA-256 `63b755db420e40c2580fa065a79686f9b862aed1361c61fba811093b2079cea9`; it pins 18/18 source files and exact runtime PhysicalAddr24 bases. RSP overlay ELF SHA-256 is `22fb6e4d8b5f7e9447636b52c717861c024b866cd53c2d552b077f834d93649f`; its loadable text/data section hashes are in the manifest. Receipt and individual artifacts are in the private bundle.

## Change and host evidence

The Q6 guest now waits 3,000 ms after USB logger/AUX initialization, emits short ordered stages before mailbox initialization, after a successful mailbox begin, and after RSPQ plus overlay registration, then emits the existing START only after a fresh run token and mailbox records pass. A false mailbox begin still emits the existing FAIL line. The stack entry remains `t64_stack_entry` at `0x80000400`, sets stack `0x801F0000`, and jumps to `_start` at `0x80000410`.

The focused boot-stage/stack test passes (2 tests). The post-commit `make -f Makefile.q6 candidate-check` exits 0, including the host mailbox tests, 1,920-row CPU oracle/production comparison and overflow rejection, verifier suites, disabled-runner guard, event DAG, and linked entrypoint check. The candidate remains `NOT_REGISTERABLE`; the prediction sidecar binds this ROM and manifest while supplying no numeric Tick forecast.

Pinned libdragon source `preview@39d0d6096130836a65710da6730290701d060272` shows line-buffered USB logging and SC64 writes in chunks up to 512 bytes at `0x13800000`; each stage is shorter than one chunk and the Q6 mailbox target is `0x13F00000`. This is source-derived path evidence, not physical validation.

Repeated builds changed only the RSP overlay ELF's temporary object basename in `.strtab`; observed text/data section hashes and the main ELF, link map and ROM remained stable. The private receipt and manifest bind the exact copied overlay ELF bytes for this build.

## Lead-run procedure and interpretation

Use the single bounded launch order in private `run_command.txt`: within one bounded SC64 session, upload using `upload --reboot --save-type sram --no-shadow`; only after success create and fsync a fresh exclusive UUID marker, start `debug --no-writeback` with stdin held open, capture raw bytes for 20 seconds, close the capture, and perform ROM readback afterward. Do not send a separate AUX reboot. No console action or physical run occurred while building this candidate.

Only generic `[Debug]: Started` means Q6 progress was not observed. `pre_mailbox` without `post_mailbox` places the stall in mailbox initialization or immediately after that boundary. `post_mailbox` without `post_rspq_overlays` places it in RSPQ initialization or overlay registration. All three stages plus START show these startup steps returned and the valid token was emitted; they do not establish workload correctness or performance. Preserve any failed capture and do not relabel it as a performance result.
