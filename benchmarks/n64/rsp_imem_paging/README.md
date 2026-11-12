# RSP overlay placement fixture

Build-only companion to [the paging design](../../../docs/research_notes/rsp_imem_paging_design.md), Beads b-rx1p.1. This is a linker/loader-outline experiment, not a ROM, a production pager, or an execution/timing result. No console or SC64 access is required.

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
make -C benchmarks/n64/rsp_imem_paging test
```

The default build directory is `/Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro`; override `BUILD_DIR` for an independent run. It holds the ELF, map, disassembly, extracted sections and expected-failure logs. The build uses the installed N64 toolchain.

## What the build establishes

All quantities in this paragraph are **VENDOR/DOC — source/build facts**, located in `pages.ld`, `rsp_pages.S`, and the generated `pages.map`: a reserved 256-byte resident window contains an 80-byte aligned loader outline. Each 2,304-byte page links to `0xA4001100`; the pages share an execution address but have distinct file/load extents. The extracted page total is 4,608 bytes; allocated section sizes total 4,688 bytes, and the load-image span including the resident reservation is 4,864 bytes. Most page bytes are deliberate padding, not useful optimized code. Resident and page payloads are divisible by 8 bytes.

The loader outline drains `DMA_BUSY | DMA_FULL`, reads a prevalidated immutable descriptor, uploads the selected page from RDRAM, waits for completion, then enters the shared window. Each page writes a different marker to DMEM and returns to permanent code. The CPU must own initial setup and relinquish the SP DMA channel until halt. Runtime descriptor validation, recovery, queue integration and a page ABI are intentionally absent.

`make test` verifies the shared entry addresses through linker assertions and the extracted lengths. Its negative links reject a relocation between mutually exclusive page sections (`NOCROSSREFS`) and a resident region that intrudes into the replaceable window. These checks catch placement errors that a total instruction count misses.

`NOCROSSREFS` does not prove arbitrary control-flow reachability, numeric or manually encoded jumps, resident-to-page references, runtime descriptor validity, executing-PC exclusion, or physical DMA timing. The disassembly must still be audited. An Ares execution harness and physical correctness runs belong to b-rx1p.3/b-rx1p.2; neither was run for this fixture.

## Reproducible build receipt

**VENDOR/DOC — local build**, tool identifiers: `mips64-elf-gcc (GCC) 16.2.0`, `GNU ld (GNU Binutils) 2.45`. The command above passed the positive link/extraction checks and both expected linker failures. These are build facts, not ARES or MEASURED-PHYS results.
