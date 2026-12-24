# Cache layout step (arm64 macOS)

The VR4300's caches are direct-mapped (16 KB code, 8 KB data), so where the linker puts functions and static buffers
decides what evicts what. This step orders them from a trace of one token and relinks. Only addresses change: no code,
no added RAM, the same object files (checked). A layout belongs to one build; run it again after any code change.

    # 1. an emulator build of the same source with -DN1_CT added (demo.c then marks where each token starts)
    ./trace.sh EMU_BUILD TRACE_DIR          # about 10 min; needs ares with T64_CACHE_TRACE (set ARES=...)
    # 2. lay out a step5 build tree and write OUT/PROGRAM-rom.z64
    ./lay.sh TRACE_DIR BUILD_TREE OUT 600 demotest samptest demo     # about 12 min

`step5.sh build` runs step 2 itself on every tree (`T64_LAY=0` skips it): the laid ROMs take the names `test` and `card`
use, and the ones as linked are kept as `*-rom-unlaid.z64`. It orders from one stored trace, mac.local
`T64-build/n1-lay-trace` (`T64_LAY_TRACE`), which pairs with a newer build section by section by name. An old trace
costs some of the gain and cannot change an output. Make it again (step 1) after a large change to the decoder.
The emulator build of step 1 is made with mac.local `T64-build/n1-speed/site2/mac_emu_x.sh` (not in the repo).
`compare.py BASE NEW` compares two emulator runs token by token (ids, checksums, time, cache misses).

`order.c` (tensor64-fpga, after tensor64-planner's `cplace.c`) replays every traced access against both caches for each
candidate order and anneals over orders. Placement from a trace follows
[Gloy and Smith](https://cseweb.ucsd.edu/~calder/abstracts/MICRO-97-PP.html) (code) and
[Calder et al.](https://cseweb.ucsd.edu/~calder/abstracts/ASPLOS-98-CCDP.html) (data); exact replay replaces their
pairwise conflict graphs, which the small trace and caches can afford.
