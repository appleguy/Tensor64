Thanks. Your host test reproduces on our side (cc, PASS: 5 shapes x3 + exhaustive 16x7x11, 70,528 rows). We will A/B
SOL6 against SOL5 on the physical console and check your guard and DMA claims; you will get those numbers later.

Now the main target from the brief: a kernel at least 1.5x faster than SOL5 on the same contract. Your own schedule puts
the unpack+MAC core at ~204 cycles per 8x64 tile, i.e. ~3.2 VU ops per 8 MACs. The brief lets you change the on-medium
weight layout (still 4 bits per weight; we repack offline) and the DMEM layout. Evaluate, as ideas rather than mandates:
packed byte loads (LPV/LUV/LHV/LFV place bytes at bit 8 or bit 7 of each lane) to cut nibble-extraction ops; layouts in
which one VU op exposes two nibbles; folding the -8 zero point into the activation side (group sums are supplied);
reusing one weight load across more MACs; using the 48-bit accumulator's width instead of extracting per segment.

Also: where do the other ~60 cycles per tile go (~265 implied by the measured 120.7 MMAC/s minus your ~204)? Design a
cheap console probe that splits them into SP DMA wait, RSPQ command overhead and loop control; we will run it.

Deliver the same five items as the brief, with a new set of pre-registered MMAC/s predictions (+/- range) for 512x512,
1024x512, 512x1024 and 8192x128. If you conclude 1.5x is impossible under the contract, give a lower bound on VU ops per
8 MACs and the argument for it. Keep the MEASURED / REPORTED / ANALYTIC labels.
