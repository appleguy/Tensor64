# Agent reference detail (moved from AGENTS.md {{d}})

Verbatim sections moved out of AGENTS.md to keep the first-turn context within budget. AGENTS.md keeps a short pointer to each.

## Mandatory N64 research skills for hardware and architecture audits

When auditing PI/RDRAM/RSP/SummerCart64 performance, model co-design, memory systems or physical measurements, explicitly **load and follow** `.agents/skills/n64-reference-research/SKILL.md`, `.agents/skills/codesign-provenance/SKILL.md`, and `.agents/skills/physical-evidence/SKILL.md`. The local expanded source-of-truth research corpus is `/Volumes/sNVM/workspaces/Tensor64/research/n64-research` (not the smaller historical Tensor64 index). Read its `AGENTS.md`, `n64-reference/RESEARCH_MAP.md`, `skills/README.md`, and `skills/n64-corpus-navigation/SKILL.md` before trusting secondary summaries. Select and read only the pertinent specialized skills in `/Volumes/sNVM/workspaces/Tensor64/research/n64-research/skills/`, especially `n64-pi-dma-analysis`, `n64-rdram-and-ri`, `n64-cache-and-dma-coherency`, `n64-rsp-and-sp-dma`, `n64-summercart64`, `n64-physical-measurement` and `n64-cartridge-streaming-engram`. The corpus skill `tensor64-codesign` covers the historical October method. For current ownership and methods use the [project guide](TENSOR64_APM.md) and the workspace’s `reporting/knowledge.md`. For RSP IMEM paging, overlays and code-swap cost, load `.agents/skills/n64-rsp-imem-paging/SKILL.md`. Record primary-source locators and distinguish physical-console measurements, simulations, emulator behavior, and projected performance. Do not upload, publish or copy private/restricted source files into this repository. These instructions apply immediately to any in-progress audit that reads AGENTS.md, without restarting inference or the agent.

The highest-priority work is now:

1. collect high-quality physical telemetry for CPU, RSP, PI, SP DMA, RDRAM/RI, caches, synchronization, contention, alignment, queueing, and overlap;
2. turn those measurements into a calibrated hardware/software co-design simulator with explicit uncertainty and held-out validation;
3. define and simulate N64-native candidate model architectures, including prospective architectures for which no trained checkpoint exists yet;
4. implement performance probes / synthetic execution plans for promising candidates before training when that isolates hardware viability efficiently;
5. train small candidate models and run common evaluations to measure quality, scaling behavior, and architecture tradeoffs;
6. use the combined physical-performance and training-quality evidence to choose what Tensor64 should become.

See `docs/USER_REQUIREMENTS.md` for authoritative User and Owner Requirements (1-2 tok/s high-quality target, maximizing SummerCart64 cartridge capacity up to 64MB-512MB, exploring multiple architectures, and Colibri systems inspiration). See `docs/CURRENT_PROGRAM_STATUS.md` for the authoritative current phase, evidence priorities, and near-term decision loop. See `docs/PHYSICAL_N64_BENCHMARK_LADDER.md` for the physical measurement program.


## SC64 hardware locking & reliable software reset protocol

Shared physical N64 hardware operations (SummerCart64 over USB/FTDI) MUST adhere to [`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`](docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md):
1. **Unified Session Manager (`scripts/sc64_lock.py`):** Wrap all console operations in `with sc64_session(...):`. This acquires the shared lock with bounded queueing (`wait_timeout`), verifies serial port accessibility and cart responsiveness, enforces a watchdog `hold_timeout`, and on exit, exception, or signal uploads the digest-pinned idle ROM when available (otherwise it issues the legacy AUX reboot). The park ROM keeps VI on (status screen) and sc64aux_reboot()/quiesce blank VI_CTRL before reboot or HALT echo so the next ROM never inherits stale scanout; AUX reboot alone restarts the ROM still staged in Cartridge SDRAM.
2. **Guest Crash Resiliency (`benchmarks/n64/crash_recovery.c`):** Every benchmark ROM entrypoint (`main()`) must invoke `t64_crash_recovery_install();` as its very first executable line and link `crash_recovery.o` + `sc64aux.o`. If an unhandled CPU exception occurs, the handler logs diagnostic output over USB, enters a bounded 8-second AUX polling window, and automatically executes `sc64aux_reboot()`, preventing the console from ever deadlocking on an unserviced crash loop.
3. **Console Reset Utility (`scripts/sc64_console_reset.py`):** When recovering a console or verifying responsiveness, use `python3 scripts/sc64_console_reset.py` to acquire the lock, issue an AUX reboot, verify cart recovery, and upload the pinned park ROM unless `--no-park` or `T64_SC64_TEARDOWN_PARK=0` is set.


## Historical Falcon status

Falcon-H1-90M is retained as a reference workload and optional historical bit-exact regression oracle. Notable historical gates include: fixed-point epilogue `c488897` default OFF because it diverges at token 15; vocab shortlist `60a76e6` default OFF because exactness was only established at K=25. New Falcon-specific optimization work is paused unless explicitly requested.

