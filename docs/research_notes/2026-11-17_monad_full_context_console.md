# Monad FP32 full-context console attempt

Run: 2026-11-17T21:24:45Z on SC64 SCv2 (`SC64A9NQ69`); runner session via `sc64_session`, teardown parked the idle ROM.
ROM: `t64-monad-port` producer branch, source commit `89f007ed`; SHA-256 `f05720f2bf572c292b0c7d744a02ecd9c278216b7b6406643a3a6ad1806640e4`.
Host expected: `fp32_host_expected.txt`, 128 rows (n=0..127); IDs match the regenerated `fp32_expected.json`, all rows carry an 8-hex hidden CRC.
Result: FAIL before token generation (`0/128`); guest printed `STATUS,sdram_kv_selftest,failed,cart_size=66977792` then `T64BENCH,MONAD_EXIT,0`. No first ID/CRC divergence exists because no token was emitted.
Capture: `/Volumes/NVM/Tensor64-Private/results/monad_fp32_full_context_20261117T212445Z` (`guest1.log`, `result.json`, `upload1.log`).
An initial invocation stopped before upload because the producer worktree lacked the deployer symlink; `sc64_console_reset.py` verified SCv2 and parked, then the run used the console worktree's lock/live modules. Await a corrected SDRAM-KV ROM before retrying; no kernel or ROM changes made here.
