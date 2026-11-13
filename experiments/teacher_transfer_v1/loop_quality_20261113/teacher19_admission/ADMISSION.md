# Matched teacher19 admission

- Allocation: `t-train.8` x1-driver lease rows for GPU0/1, tensor64-lead; refreshed vacancy, no competing compute process on either device, 65 GB T free. GPU2 was fenced and untouched.
- Prior queues COMPLETE, eight loopdone and 400-line outputs present; recipe `d1144a9f`, manifest `627c0553`, T source `code-t19v2-e3d0a609`, manifest/tree/import checks passed. E was read-only.
- Qwen: trainer PID 894748 on GPU0 `2032d9d2`, run `t19v2.sqqwen.seed19.sqqwen19.gpu0.ztO9ZnoS`, start-record SHA prefix `851e808a`.
- Nemo: trainer PID 894749 on GPU1 `655783b2`, run `t19v2.sqnemo.seed19.sqnemo19.gpu1.EHZKycWr`, start-record SHA prefix `c4aaf816`.
- Both starts bind seed 19, batch 32, micro 16, learning rate 5e-5, warmup 8, one epoch, execution recording, pinned base/tokenizer/teacher/replay inputs, CUDA device and staged source hashes. Input hashes and on-disk imported-source hashes are not immutable snapshots or proof of loaded bytecode.
- **Receipt gate defect:** both starts include `__mp_main__` with the same hash as `__main__` (`abcd5c45`); the pinned receipt verifier does not map this alias to the staged trainer and will reject it as unpinned. Gate remains intact; no export or panel completion is claimed. Do not bypass it. Training was not interrupted.
- Finite completion/error owner: local tmux `t64-quality-queue-notifier`, watcher PID 72122; deadline 12 hours, 20-second remote/mail bounds, three bounded mail retries, per-arm/run/event dedup on ordinary polls. Mail route probe reached `codex-queue` (transport accepted; reading unconfirmed). A crash after successful delivery before state save can duplicate an alert. Runtime is retained in this branched worktree; do not clean it while watcher is alive.
- CPU tests: `TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp GO111MODULE=off go test -v ./...` in this directory: PASS, including success/error, dead retained pane, run-ID dedup, failed-send retry, deadline event, and an actual 20-second timeout. No result, correctness or teacher-winner claim follows from admission.

## Terminal update

Both trainers completed their update loops, but both arm recipes ended `ERROR rc=1`: the actual pinned verifier reported `reject:source-unpinned-or-drift:__mp_main__`. Neither reached export or panels; weights and execution records remain on T. The failure is a receipt/source-identity guard failure, not a teacher result. No process was interrupted or rerun.

The watcher sent both run-specific `ERROR exit` alerts to the lead mailbox and exited after observing both terminal states; delivery was queued, not confirmed read. Before the requested same-pane replacement could occur, the pane and PID had already exited normally, so no live process was restarted. Its state (including original deadline and both sent keys), previous log and pinned executable were copied without alteration to `/Volumes/NVM/Tensor64-Private/working/teacher19-notifier-v1`; executable SHA prefix `954a18eb`. The earlier sentence about keeping the branched worktree while the watcher is alive no longer applies. Private runtime artifacts are not in Git.
