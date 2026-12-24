# Cache layout step (arm64 macOS)

The VR4300's caches are direct-mapped (16 KB code, 8 KB data), so where the linker puts functions and static buffers
decides what evicts what. This step orders them from a trace of one token and relinks. Only addresses change: no code,
no added RAM, the same object files (checked). A layout belongs to one build; run it again after any code change.

    # 1. an emulator build of the same source with -DN1_CT added (demo.c then marks where each token starts)
    ./trace.sh EMU_BUILD TRACE_DIR          # about 10 min; needs ares with T64_CACHE_TRACE (set ARES=...)
    # 2. lay out a step5 build tree and write OUT/PROGRAM-rom.z64
    ./lay.sh TRACE_DIR BUILD_TREE OUT 600 demotest samptest demo     # about 12 min

`step5.sh card` writes the tree's own unlaid ROM: to card a laid one, copy `OUT/demo-rom.z64` into the tree first.
`compare.py BASE NEW` compares two emulator runs token by token (ids, checksums, time, cache misses).

`order.c` (tensor64-fpga, after tensor64-planner's `cplace.c`) replays every traced access against both caches for each
candidate order and anneals over orders. Placement from a trace follows
[Gloy and Smith](https://cseweb.ucsd.edu/~calder/abstracts/MICRO-97-PP.html) (code) and
[Calder et al.](https://cseweb.ucsd.edu/~calder/abstracts/ASPLOS-98-CCDP.html) (data); exact replay replaces their
pairwise conflict graphs, which the small trace and caches can afford.
