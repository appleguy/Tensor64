# G3 console probe feed for b-7bk.12.2

Generated from `inventory.json`; UNKNOWN means no accepted cost for the G3 operation boundary. Run only under the console lane's hardware preflight/authorization.

| Probe | Status | Runtime relevance | Scope |
|---|---|---|---|
Existing diagnostic measurements and their domains are listed in inventory.json measured_evidence_map; requests below are remaining coverage, not claims of no measurement.

| cpu-int-pipeline | measured-partial-needs-domain-expansion | direct | VR4300 32/64-bit integer ALU; MULT/DMULT plus HI/LO consumers; DIV/DDIV dependent and independent; load-use, branch and load/store formats. (PROBES.md #1) |
| cpu-fpu-pipeline | measured-partial-needs-domain-expansion | direct | F32 add/mul/div/sqrt/conversion as dependent chains and independent streams; FCSR, FR, denormals and exception behavior. (PROBES.md #2) |
| cpu-load-branch-hazards | needs-console-probe | direct | G3 CPU load-use and branch-delay behavior across cache hits/misses; vary integer/FPU loads and taken/not-taken branches. (PROBES.md #3) |
| rsp-su-vu-pipeline | measured-partial-needs-domain-expansion | direct | Per-op G3 VU/SU cost, ACC/VSAR, vector loads and legal/illegal SU+VU pair throughput and hazards. (PROBES.md #4) |
| rsp-dmem-access | needs-console-probe | direct | G3 RSP aligned/unaligned scalar/vector DMEM loads and stores, merge/boundary behavior, and dependent-use timing. (PROBES.md #5) |
| sp-dma-boundaries | measured-partial-needs-domain-expansion | direct | GEMV/attention internal SP DMA size, direction, alignment, launch/first-byte/completion; active+pending queue and CPU activity. Tick omits these kernel-internal DMA edges. (PROBES.md #6) |
| cpu-rsp-handoff | measured-partial-needs-domain-expansion | direct | G3 submit/syncpoint/wait and tile-counter polling; start-to-first-op, poll CPU cost, queue occupancy and same-ROM interrupt/event-wait comparison. (PROBES.md #6) |
| cache-coherence | measured-partial-needs-domain-expansion | direct | G3 writeback/invalidate lengths and line states; dirty-neighbor correctness; CPU/RSP DMA ownership and warm/cold cache costs. (PROBES.md #7) |
| shared-rdram-contention | needs-console-probe | direct | Concurrent G3 CPU cached/uncached accesses, PI cart reads and SP DMA; identify RDRAM placement and distinguish pairwise/triple-device service. (PROBES.md #7) |
| rdp-compute | not-relevant-to-current-g3-path | none | The modeled G3 runtime has no RDP commands or RDP operand path; general combiner/blender numeric feasibility is a separate architecture experiment. (PROBES.md #8) |
| tmem-as-scratch | not-relevant | none | TMEM is RDP texture storage, not CPU/RSP-addressable scratch; not a G3 candidate data location. (SKILL.md §RDP fixed-point path) |
| questionable-rsp-opcodes | needs-console-probe | not-currently-used | Silicon conformance for VMULQ/VMACQ/VRNDP/VRNDN and neighboring encodings before any candidate relies on them. (PROBES.md #9) |

Source probe recipes: `/Volumes/NVM/n64-research/skills/n64-numerics/PROBES.md`; no console action was performed by this inventory lane.
