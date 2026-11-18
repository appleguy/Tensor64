# Console run (only after lead confirms restoration)

Build: `make -j8 -C benchmarks/n64/numerics_bench_v1/epilogue all`; compute `shasum -a 256 benchmarks/n64/numerics_bench_v1/epilogue/epilogue.z64`.
Kill stale `run_*_physical.py` runners before the session. Run `python3 benchmarks/n64/numerics_bench_v1/epilogue/run_console.py --rom benchmarks/n64/numerics_bench_v1/epilogue/epilogue.z64 --sha <SHA256> --out <NEW_PRIVATE_OUTPUT_DIR>`; confirm `[sc64_session] Teardown: parked console` and TV idle. The runner validates checksums and writes per-scale timing in verified.json.
