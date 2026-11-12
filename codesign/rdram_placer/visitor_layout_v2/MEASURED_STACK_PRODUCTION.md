# Production-ROM stack high-water (b-7bk.5.2)

Paint variant of SFT-C (same inputs/flags as ROM 470f81f2 plus --g3-stack-paint --moe-gap 4:1773312; ROM sha 602252b1..., not byte-identical to 470f81f2 because of the paint code and gap).
Run: /Volumes/NVM/Tensor64-Private/working/b-7bk52-stackpaint/run1 (T75 PASS, 128/128 token IDs and logit CRCs; STATUS heldout_x5_v6 passed).
Line: T64SAMPLE,STACK,initial_bytes=544,painted_bytes=62848,observed_bytes=14144,paint_hit=1
High-water stack depth (from RDRAM top, incl. 544 B at paint time): **14,144 B**. Paint covers all stack below sp-2 KiB, so this is the full-run maximum on the production code path.
This supersedes the 14,704 B proxy from the separate diagnostic ELF (the proxy was 560 B pessimistic); the ledger JSONs still carry 14,704 as a conservative bound.
Note: paint is written once at run start; stack above sp-2 KiB at start (544 B initial) is not painted but is below the 2 KiB gap, so it is covered by the initial figure.
