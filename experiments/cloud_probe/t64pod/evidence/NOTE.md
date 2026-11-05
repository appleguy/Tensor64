# T-43 evidence

`quote.json` is the sanitized authenticated, read-only quote from the new CLI.
It reconciled lifetime account spend, checked all pod/network/global-volume
pages, and read current Secure Cloud catalog availability. No resource was
created, deleted or reserved. Account IDs and credentials are omitted.

The operational append-only ledger is
`/Volumes/NVM/AI_Agent_Runtime/state/runpod/t64pod-ledger.jsonl`.
Initial raw read-only API snapshots remain private in the NVM runtime scratch
group `t43-*.json`; they are diagnostic evidence, never scheduled for deletion.
No paid-run checkpoint, CUDA or G2-B quality claim is made.

`tests.txt` records the deterministic fixture suite; `validation.txt` records
the narrow static/build checks and target. The native binary stays under
`/Volumes/NVM/Tensor64-Private/working/t64pod/bin/mac-m2-ultra/` and is not committed.
Source/tests/README and this small evidence group are retained in canonical main.

The destination was detected as M2 Ultra, 24 physical/logical cores, with LSE,
DotProd and I8MM. The binary is Mach-O arm64 with `GOARM64=v8.5`; the atomic
instruction bytes and LLVM's LSE decode are recorded in `atomic-disassembly.txt`.
Generic architectures were not bundled.
Static analysis uses local/offline dependency resolution. The vulnerability
database scan was not run because this issue permits external network access
only to Runpod's API.
