# FPGA tooling options for SummerCart64 profiler

Checked {{d}}; live primary-source links below. Recommendation is based on upstream project/vendor documentation; no hardware was contacted.

## Ranked recommendation
1. **Fastest safe path: Diamond 3.14 on Windows 10/11 x64 (WRX80), with its free annual MachXO2 licence.** SC64 already has a Diamond project; preserve its constraints/IP and use the vendor flow for the first experimental image. Keep the known-good firmware binary and recovery plan. Diamond 3.14 supports MachXO2, Windows 10/11 and Ubuntu/RHEL Linux; it is not a macOS product. Licence is free, node-locked, annual and renewable. Request it from Lattice using the machine's physical NIC MAC; do not assume a container/virtual MAC is permitted. Terms/materials reviewed do not settle that question.
2. **Best long-term: open Yosys + nextpnr-machxo2 + Project Trellis/prjtrellis for reproducible CLI exploration, but retain Diamond as release authority** until exact design features and bitstream have been validated against hardware/vendor flow. Open tools are promising/experimental for XO2, not yet a risk-free substitute for SC64 release firmware.
3. **Hybrid now:** run lint/simulation/formal/resource checks with open tools; final implementation and bitstream in Diamond. SC64 normal firmware update accepts a firmware image via USB/deployer; this is not demonstrated to be an SRAM-only FPGA load. Treat update as persistent flash programming, not volatile trial.

## Options
| Tool | Licence/cost | MachXO2-7000 fit | Headless / agentic fit | Main risk |
|---|---|---|---|---|
| Lattice Diamond 3.14 | Free one-year node-locked, renewable; paid annual options also listed | Vendor-supported; exact part family in 3.14 | CLI flow possible; Windows/Linux x64, not macOS | Physical NIC address binding; container MAC terms unclear; use Windows host |
| Lattice Radiant / Propel | Vendor software | No evidence of MachXO2 support; Diamond is listed for it | CLI varies | Do not migrate project absent explicit device support |
| Yosys + nextpnr-machxo2 + prjtrellis | Open source | Device database includes LCMXO2-7000HC; nextpnr labels XO2 experimental | Strong CLI; suitable for automated iteration | Primitive coverage, timing, packing and exact-board validation not equivalent to vendor signoff |
| openFPGALoader | Open source | Documents MachXO2 SRAM and flash programming | CLI; adapter support varies | Requires supported JTAG adapter/electrical interface; CH341A SPI clip is not a JTAG probe |
| Verilator/cocotb/SymbiYosys | Open source | HDL verification, not device implementation | Excellent scripting/CI fit | Not bitstream generation or physical timing signoff |

## Design / hardware implications
The project file is `sc64.ldf`; source includes `memory_flash.sv` and `n64_flashram.sv`. Inspect actual RTL/IP and constraints before choosing open flow; this scan did not establish coverage of every instantiated primitive (PLL, EBR, UFM, I/O configuration). nextpnr upstream explicitly calls MachXO2 experimental; its release history reports adding MachXO2/3 timing support, but this is not a guarantee of vendor-equivalent timing. Trellis lists the target device. No confirmed SC64 open-tool-built image was found in this scan.

SC64's documented firmware update is via USB/deployer and a firmware file. It is distinct from direct JTAG SRAM loading. openFPGALoader documents MachXO2 SRAM/flash programming; use a supported JTAG adapter and confirm voltage/pinout. The reported CH341A clip is an SPI programmer, not a direct JTAG interface; do not connect it to J3 without board-level documentation. J3 Tag-Connect signals/pinout and whether it exposes JTAG, UART or another interface remain unverified from sources opened here. No CH341A capability established for the SC64 board.

## Agent-friendly tools
Diamond's scripted/CLI implementation and open-source CLI flows can be driven by an agent, but proprietary licensing/GUI and hardware validation remain operational constraints. Verilator, cocotb and SymbiYosys are mature general verification tools; they do not solve MachXO2 place/route/bitstream. I found no production-grade HDL-specific MCP/agent tool that replaces the FPGA toolchain; LLM RTL agent projects should be treated as experiments, not signoff.

## Owner actions
- Request Lattice Diamond free licence for MachXO2 against the WRX80 physical NIC MAC; install supported 64-bit Diamond 3.14 on Windows 10/11.
- Before any flash: inspect J3 schematic/pinout, back up the existing firmware, verify the exact target and programmer voltage, and establish recovery procedure.

## Unresolved
- Whether a VM/container MAC satisfies Lattice licence terms (no affirmative permission found).
- Complete primitive inventory/coverage for SC64 RTL and open-flow fit; exact J3 wiring; SC64 USB firmware update's FPGA volatile-load behavior; tested CH341A/JTAG adapter compatibility.
- Student/academic programme: no distinct public student entitlement affecting Diamond MachXO2 found; ask Lattice/academic representative.

## Sources opened (primary)
- [Diamond licence matrix](https://www.latticesemi.com/Support/Licensing) — free/annual/node-locked options; accessed {{d}}.
- [Diamond 3.14 release notes](https://media.latticesemi.com/-/media/LatticeSemi/Documents/ReleaseNotes/Diamond/Diamond_3-14_Release_Notes.ashx?document_id=54421) — devices, OS, physical MAC basis; accessed {{d}}.
- [Diamond download/docs](https://www.latticesemi.com/latticediamond/download/~/~/63?ActiveTab=User+Manual) — renewal/request workflow; accessed {{d}}.
- [nextpnr README](https://github.com/YosysHQ/nextpnr) — MachXO2 experimental status; accessed {{d}}.
- [nextpnr release notes](https://github.com/YosysHQ/nextpnr/releases) — timing support updates; accessed {{d}}.
- [Project Trellis device list](https://github.com/YosysHQ/prjtrellis/blob/main/devices.json) — 7000HC device entry; accessed {{d}}.
- [openFPGALoader Lattice docs](https://trabucayre.github.io/openFPGALoader/vendors/lattice.html) — MachXO2 SRAM/flash; accessed {{d}}.
- [SummerCart64 FAQ](https://summercart64.dev/faq.html) and [firmware update tutorial](https://64dd.org/tutorial_sc64.html) — USB/deployer update; accessed {{d}}.
