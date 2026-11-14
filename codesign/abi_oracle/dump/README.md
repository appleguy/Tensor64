# dump/: host C per-pass hidden dumps (t-train.17.2)
- `abi_dump.h` opt-in hooks (`-DT64_ABI_DUMP`; no-op otherwise); `abi_dump_probe.c` T75 replay driver (pos 0..255).
- `build_dump.py --build <archived g5l2 build> --out <Private dir>` copies the build's source snapshot, patches the copy, builds `abi_dump_probe` / `abi_nodump_probe`, checks flag-off object identity.
- run: `T64_G3_ASSETS=<build>/build/obj/fsroot <out>/abi_dump_probe <build>/oracle/weights_full.bin <build>/oracle/prompts.bin <build>/engram_kv_fused.bin <build>/engram_norms.bin <bank> <build>/oracle/moe_experts.bin <outdir>` (~30 s).
- check: `python3 read_dump.py check --run <outdir> --expected expected-t75.txt --cap <b-wza2-t75-20261113-v2>`; test: `python3 -m unittest test_read_dump`.
- Dumps: /Volumes/NVM/Tensor64-Private/working/abi-oracle-dumps-20261113/ (MANIFEST.md there).
