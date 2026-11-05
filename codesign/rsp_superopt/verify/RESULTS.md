# T-22 verifier evidence

Implementation: `rsp_equiv`, Python library API, source expansion/word encoding,
resource graph, sequential interpreter, pinned Ares bridge, two existing C
references, seeded tile fixtures, and mutation gate. No production kernel or
other agent's paths changed.

The incumbent Batch loop has 218 instructions per 512 MACs: 184 VU, 34 SU.
Its conservative dependency graph has a 177-instruction unit-latency critical
path. This is an instruction-level search input, not physical timing.
The separate Run OPP1/padded variants are also exercised. Their instruction
counts are 236/243; OPP1 is not a Batch compile-time variant in this source.

Each target runs 10,000 random tiles (seed 1996) and 59 adversarial tiles on
both the Python interpreter and the pinned Ares RSP engine, against both
existing C references. Each full target run is repeated, with identical
reports required. Every comparison includes output/guard bytes and complete
interpreter/Ares architectural state. See `baseline.json`, private
`run-opp1.json`, `run-padded.json`, and `suite.json` for actual pass records.

The seeded mutation gate (2205) must reject 240 distinct wrong sequences:
dropped saturating arithmetic, changed ACC slices, DMEM address errors,
element selector errors, dependent swaps, and flag clobbers. The compact
`mutation-report.json` records each site's reason, candidate hash and witness;
the private full report retains all words. Witnesses replay on both engines.
The gate records zero misses or invalid variants in the final report.

Eighteen focused unit/integration tests pass. They cover partial vector
dependencies, all flag banks, ACC_LO preservation by VMADH, ACC48 wrapping,
saturation/clamp edges, address aliasing, both branch outcomes and delay slots,
internal register renaming, fixed live inputs/outputs, and legal scheduling.

Private artifact group: `/Volumes/NVM/Tensor64-Private/rsp-equiv/T-22/`.
It contains full reports, exact engine provenance, retained bridge/reference
libraries and build logs, and the early failed mutation-set audits. The latter
are preserved to distinguish invalid test mutations from verifier escapes:
the first set included constant-selector changes and commutative ACC swaps;
the second isolated a false ACC_LO dependency on VMADH. Both generator and
graph were corrected before the final gate. The initial bridge crash was due
to missing Ares debugger-node initialization and was corrected before tile
comparisons. No failed attempt is used as passing evidence.

Source revision and hashes are pinned in the JSON records. Binary and raw
reports remain private; the source, compact report and Batch baseline are
committed here. No GPU, WRX80, SC64, console, or external-network execution.
Full transcripts remain with the Paperclip run on NVM.

Limits: finite test evidence; conservative dependency graph; global bijective
internal-register renames only; rewrites remain uncertified despite a possible
dynamic pass; no pipeline-hazard or physical-performance proof. Ares is loaded
from the existing profiler archive, with original build settings, and the new
bridge/reference objects are compiled natively for the detected host. Use one
Ares caller per process. A changed source or engine requires fresh reports.
