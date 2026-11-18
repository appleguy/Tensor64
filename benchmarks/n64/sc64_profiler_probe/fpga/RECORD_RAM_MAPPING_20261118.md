# SC64 profiler: record-RAM mapping feasibility (host only)

**Decision:** A record-RAM mapping hint alone is not a closure plan.
Keep SD-safe topology and the live flash hold. If there is a later
integrated area pass, use the distributed-to-EBR mapping as an isolated
control before considering architectural changes or more route seeds.

The SD-safe C1 hierarchy previously measured **3318/3432 slices** with
20/26 EBR in Diamond. At least 230 mapped slices must disappear to get
at or below 3088 used. The old 64DD-named BRAM cut is not a legitimate
alternative: that memory also serves MCU SD initialization. The 8 KiB
general buffer and SD initialization path stay intact. The separately
measured PI and SD timing misses, and the nondiscriminating boot sim,
are not fixed by this memory experiment.

## Reproducible comparison

`compare_record_ram_mapping.py` synthesizes a **single profiler
module** using the MachXO2 Yosys target. The two forced runs add only
a Yosys mapping attribute to the same 64×16 declaration; no read
latency, access semantics, protocol, or original RTL files are edited.
The standard behavioral test still runs on the unmodified public RTL.
This is neither mapped-netlist functional verification nor Diamond
placement. In particular, open synthesis chooses an EBR without a
Yosys annotation, so its automatic result is **not** a prediction of
Diamond's handling of the vendor comment.

| Input | Forced variant | LUT4 | FF | Carry | Distributed 16×4 | EBR |
|---|---|---:|---:|---:|---:|---:|
| Actual SD-safe 48-bit profiler | distributed | 870 | 578 | 127 | 16 | 0 |
| Actual SD-safe 48-bit profiler | one EBR | 833 | 602 | 127 | 0 | 1 |
| Public 64-bit profiler | distributed | 870 | 674 | 135 | 16 | 0 |
| Public 64-bit profiler | one EBR | 834 | 698 | 135 | 0 | 1 |

The actual 48-bit control trades **37 ordinary LUT4 and 16 distributed
primitives for one EBR and 24 FF**, with no change in carry primitives.
These are primitive deltas, not a conversion to packed slices. They
show the size of the direct change; no evidence here supports closing
a 230-slice deficit or improving routed Fmax. Automatic and forced EBR
counts match in both inputs. Do not infer SD safety or flash readiness
from synthesis.

- Actual input: `src_prof_summary_c1/sim/t5/variants/save_trim_sdkeep/fw/rtl/n64/n64_profiler.sv`,
  SHA-256 `b100c1b920d2dc0e6214cd79a3ce93e91fb79c4749c50acf7d48270eeb1c1ceb`.
- Public input: adjacent `n64_profiler.sv`,
  SHA-256 `80c9371cfc2f7a11e0787a62b81a059966c0611bd91602a6cbefe1ead4fe389b`.
- Tool: Yosys 0.71+post, commit `5628c13240f670b97aaaca3d47940c4afb8ff572`.
  Two SD-safe reruns returned byte-identical JSON; a non-profiler input
  was rejected. Public host regression passed raw integrated unit,
  both 4 KiB summary partitions, and two decoder tests.

Run `python3 compare_record_ram_mapping.py n64_profiler.sv` from this
directory, or pass the actual SD-safe profiler path. The script emits
only JSON and retains no netlist or hardware artifact. Any future
integration needs module/PI equivalence, actual Diamond MAP area, and
TRACE setup/hold plus all 24 NET budgets on the full SD-safe design.
No hardware, private gateware, boot state, or firmware changed.
