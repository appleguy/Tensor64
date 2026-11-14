# Lever9 physical A/B/B/A runbook

## Scope and identity

This lane builds and tests software only. The command in the hardware section is for the authorized console seat; it has not been executed by the coding lane. No SC64, console or WRX80 access is needed for the local checks.

A is the current canonical trained, guarded sustained T75 control in `build-off/g5l2`. B is the default-off `--g3-ring-release` candidate in `build-on/g5l2`: Q/K/V prefix3, tail4, expert3. The default-off ROM is compared against `off-reference.z64`, created by the canonical builder at exactly the same output root.

`BUILD_LOCK.json` is the authoritative identity file. It must be written only after both builds, byte identity and host validation complete. The runner refuses a missing lock, malformed hash, ROM/manifest mismatch, compiled-source receipt drift, changed cartridge timing, changed hard RDRAM limit, or an override pointing anywhere except the pinned build. The runner never learns or substitutes a ROM pin automatically.

A ROM SHA-256: `ad66a3d8ffbd080df2868b089ad96a9ffba35db405d7262235517bac4fed572a`.
B ROM SHA-256: `f551ba4d59b3ec8c19241f5e643ac1f68825b18010172aef8fced54e43ee90de`. Both full pins and compiled-source hashes are recorded in `BUILD_LOCK.json`; no earlier or failed build is eligible.
Host target: 128 token IDs and full-logit CRC records in the pinned trained reference. A host replay is a numerical check; it does not execute the N64 PI/RSP concurrency.

## Pinned assets and runner arguments

| Purpose | Exact value |
| --- | --- |
| Trained source root | `/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom` |
| Bank | `exp-e1/sol11_bank.bin` below that root |
| Bank SHA-256 | `ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc` |
| Expected T75 | `expected-t75.txt` below that root |
| Expected T75 SHA-256 | `b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd` |
| Verification ROM | `sd_verify_build/sd_file_verify.z64` below that root |
| Physical runner | `benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py` |
| Every physical arm | `--build <pinned-g5l2> --verify-rom <above> --bank <above> --bank-sha256 <above> --expected <above> --output <RUN/arm> --verify-timeout 1200 --hold-timeout 3600 --wait-timeout 60` |
| Outer session | One reentrant `sc64_session`, wait_timeout=3600, hold_timeout=9600, preflight_ping=True, teardown_reboot=True |

The top-level `ops/sabi-sc64/cmd/sc64-run` accepts `--mode abba --lever lever9 --output-root ...`, selects this lane's `run_abba_physical.py`, and appends `--execute`. Its optional `--build-a` and `--build-b` values are accepted by the lane runner only when they resolve to the lock's exact A/B build paths. Do not pass the private asset flags to `sc64-run`: it does not expose them; the lane runner supplies the pinned values above.

## Local checks: safe in this coding lane

Run after `BUILD_LOCK.json` exists. The lane runner defaults to file-only preflight, creates no output directory, imports no hardware modules and contacts no service without `--execute`.

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
L="$PWD/codesign/binding_chain_750/lever9"
PYTHONDONTWRITEBYTECODE=1 python3 "$L/verify_build.py"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v codesign.binding_chain_750.lever9.test_run_abba
cmp "$L/off-reference.z64" "$L/build-off/g5l2/x5v6_g5l2.z64"
PYTHONDONTWRITEBYTECODE=1 python3 "$L/run_abba_physical.py" \
  --output-root "$L/abba-preflight-$(date +%Y%m%d-%H%M%S)"
jq '{schema,arms,rdram_limit_bytes,bank_sha256,expected_t75_sha256}' "$L/BUILD_LOCK.json"
```

The candidate's manifest must say `release_schedule=true`, `ring_layout=prefix3-tail4-expert3`, and `pi_phases_per_load=3`. The baseline must have the release schedule absent or false. Both use the same trained bank, sampler, context, prompt and cartridge timing. `verify_build.py` wrote passing `VALIDATION.json`: both host runs produced 128 matching records with empty stderr, default-off bytes match, and the candidate's source/ROM/geometry receipts agree. Local ABBA preflight passed the final lock. Nine persistent synthetic tests in `test_run_abba.py` pass. They cover valid A/B accounting and memory efficiency, and reject a missing B account, wrong total phase count, two simultaneous DMAs, a live DMA at completion, hard-limit overflow, CRC corruption and changed byte traffic. These local checks do not claim physical execution. Exact build/test/host replay commands and current receipts are recorded in `RESULT.md`.

## Hardware seat: exact ABBA command

Keep the trained SD bank unchanged. Select a fresh output root; do not create it first, overwrite a prior run, copy a newer ROM over a pinned arm, or retry an arm after any console result.

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
RUN="/Volumes/NVM/Tensor64-Private/working/b-7bk-lever9-abba-$(date +%Y%m%d-%H%M%S)"
python3 ops/sabi-sc64/cmd/sc64-run \
  --mode abba --lever lever9 --output-root "$RUN"
```

This runs A1, B1, B2, A2 under one outer lock; each nested sustained trial verifies the bank, runs its pinned ROM, captures SRAM/USB after timing, and checks the trained reference. Any upload, parity, guard, timeout, memory or accounting failure aborts the remaining order and parks through the normal session teardown. Do not bypass the shared lock or use `--skip-preflight`.

## Acceptance and memory limits

For every arm, require physical=true, trained/synthetic=false, 128/128 correct token IDs and full-logit CRCs, exactly 255/255 heap and stack guard checks, and the complete 255-position sustained run. The successful guest completion path must enforce max_dma_in_flight=1 and in_flight=0; the runner verifies the pinned compiled-source receipt for that assertion before any hardware access.

A emits 20 weight PI phases/token; B emits 30. The total transfer count includes all 255 token positions and must equal kv_positions x 10 loads x 2 phases for A, or x 3 phases for B. **Weight traffic remains 13,786,880 bytes/token.** B additionally emits one post-timing `G3_RING_RELEASE_ACCOUNT` containing exact loads, transfers, pi_bytes, max_in_flight, in_flight, front/tail/expert counts and sizes. The runner rejects missing or inconsistent accounting.

The hard RDRAM cap remains **8,357,228 B**. Lead direction in `lever9/INBOX.md` permits this opt-in candidate to exceed the stricter **7,597,480 B** tier; that tier is still reported, not silently redefined. The source ring allocation grows by **685,184 B**, from 4,136,064 to 4,821,248 B. Historical baseline high-water plus that allocation and the measured 368-B increase in linked static extent predicts 8,265,136 B with 92,092 B of hard margin. This is conditional on the historical baseline's remaining allocations; actual guarded runtime high-water decides whether the candidate fits.

Throughput acceptance requires B mean <=750.000 ms/token, both paired A1-minus-B1 and A2-minus-B2 savings positive, and no regression in mean final-32-token latency. Report the four individual arm means, paired deltas, median/token distribution and actual peak memory, rather than treating two B runs as a confidence interval. The runner records these measures and `acceptance_pass`; a functionally correct but slower or above-target B remains an experimental result, with the default unchanged.

The lead requested memory efficiency because the extra allocation competes with tokenizer tables and the larger vocabulary head. `ABBA_SUMMARY.json` reports saved ms per extra kB (1000 B) and KiB (1024 B) using **685,552 B total extra RDRAM**: 685,184 B of ring allocation plus 368 B of linked static extent. It also reports ring-only efficiency and saved ms per observed additional high-water kB when that measured difference is positive. Static allocation and observed peak differences remain separate fields.

## Interpret PI measurements correctly

The existing pi_window_ticks metric brackets a complete logical weight load, including shared-to-expert ownership stalls. In B it can likewise include a wait between prefix, tail and expert. It is not a device-exclusive PI occupancy measurement. Never divide that bracket by token wall time and label the result physical bus utilization. The runner leaves `physical_pi_exclusive_utilization_percent` null.

The lever8 route evidence's 65.267797 ms is the sum of two late-token refusal gaps (21.169557 and 44.098240 ms). It is not a 65-ms/token sustained baseline and must not simply be subtracted from 783.774520 ms. Report measured ABBA wall savings directly. If a later bounded owner-stamp capture is made, compare the same prefix/tail/expert phase boundaries and matching token positions, require zero lost events, and distinguish sample refusal-to-retirement from actual device busy intervals.

The detailed source explanation is in `OWNERSHIP.md`. Tick remains conditional: the known lever7 and lever3 errors prevent certifying hardware speed from the schedule graph. A passing host replay or a graph prediction is not physical performance evidence.

Single next step: the authorized console seat runs the pinned ABBA command and returns the four guarded results, measured ms saved and memory efficiency before any default change.
