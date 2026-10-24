# pi_dom1_soak_probe

Physical probe (SC64): streams a 24 MiB PRNG payload from cart SDRAM with raw PI DMA at the control DOM1 timing (5,5,15,1) and the candidate (5,4,15,0), for several DMA sizes, cart alignments and RDRAM loads (CPU uncached RMW, SP DMA ping-pong) during the DMA, word-comparing every DMA. Config list = `g_configs` in `main.c`, mirrored in `experiments/t64_quality/verify_pi_dom1_soak.py` (keep both in step).
Build: `N64_INST=$HOME/.local/share/n64-toolchain PATH=$N64_INST/bin:$PATH make`. Run: `python3 scripts/run_pi_timing_sweep_physical.py --probe soak --rom benchmarks/n64/pi_dom1_soak_probe/pi_dom1_soak_probe_S.z64` (sc64_session lock; captures in Tensor64-Private). `gen_payload.py` is a Python host helper because the PRNG stream must match `main.c` and the 24 MiB payload is generated once at build time.
Results: `docs/research_notes/2026-10-24_fast_pi_soak_v1.md`. Built ROMs and `build_S/` are untracked.
