# Legacy Falcon INT4: overlapping reservation, not a confirmed stack write

**Not the W8 lane-957 ROMs.** This file-only audit covers the retained
128-token HostMath raw-SD decoder, not its separate SD verifier. The exact
ROM and bank are pinned in the
[receipt](../../codesign/rdram_placer/falcon_int4_ring_stack_receipt.json).
At 8 MiB, boot stage 3 sets SP to `0x807ffff0` and linked `sbrk` caps at
`0x807f0000`. The decoder's embedded executable places a 976,896-byte
INT4 ring at `[0x80711800, 0x80800000)`, including all 64 KiB reserved for
the stack. It sets the head pin count to six (of 32 slabs). The startup
heap check compares the heap break with the **start** of the ring and
cannot validate the ring against the stack.

Unlike the held W8 loader, no single INT4 body slab fills this entire
interval. The regular INT4 Makefile enables the ring, for SD as well as
ROM; the raw-SD ring pumps synchronous card reads at **variable offsets**.
The direct-to-slab0 raw-SD acquire branch belongs to the ring-disabled
compile path and is not evidence that the retained decoder uses only slab0.

Replaying just the current ring's placement rules against the bank's
216 ordered body descriptors and 26 unpinned full-head descriptors for
128 cycles, the highest destination end is `0x807e9800` (26,624 bytes
below the stack). This walk assumes ordered publication/acquisition with
no reset, errors, or shortlist; it does not simulate queue timing, other
uses of the slab, code execution, or establish target safety. As a
counterexample to relying on the six-pin result as an invariant, changing
only the modeled pin count to four makes cycle 2 descriptor 2 write
`[0x807d0c00, 0x807f4c00)`, intersecting the reserved stack by 19,456
bytes. That counterexample is **not** a trace from the retained six-pin ROM.

Future INT4 candidates should enforce separate stack and staging bounds,
independently of pins, packing, wrap, and recovery path; repeat peak
residency and oracle checks after changing allocation. Neither this
cross-audit nor the historical verifier's failure to report identifies a
runtime failure cause. No target run, flash, or lane-957 action was taken.

Reproduce from the repository with:

```sh
python3 codesign/rdram_placer/audit_falcon_int4_ring_stack.py \
  --rom /Volumes/NVM/Tensor64-Private/results/falcon-sd/20261117-hostmath/falcon_sd_n64math_128.z64 \
  --bank build/falcon_sd/falcon-bank.bin
```
