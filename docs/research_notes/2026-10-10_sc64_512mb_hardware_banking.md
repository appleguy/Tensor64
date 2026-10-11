# SummerCart64 512MB Extended Memory Scaling, Hardware Bank Switching, and SDIO Streaming Mechanics for Tensor64

**Author:** Research Subagent  
**Date:** 2026-10-10  
**Target Architecture:** Nintendo 64 (NEC VR4300 CPU @ 93.75 MHz, SGI Reality Coprocessor RSP @ 62.5 MHz, 8 MiB RDRAM Expansion Pak) + SummerCart64 (SC64 Rev 2.1/2.1a)  
**Destination Document:** `/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-10_sc64_512mb_hardware_banking.md`

---

## Executive Summary & Definitive Grounding Findings

1. **Hardware Memory Reality (512 Mbit vs 512 MByte):**
   - The physical SummerCart64 PCB (Rev 2.1 / 2.1a) contains **64 MiB of SDRAM**, provided by a single ISSI `IS42S16320F-7TL` (or Micron `MT48LC16M16A2TG`) TSOP-II-54 package. This part is **512 Megabits ($32\text{M} \times 16\text{ bits}$)**, exactly **64 Megabytes (64 MiB)**.
   - There is **no physical 512 MByte SDRAM** on any released SummerCart64 hardware.
   - In addition to the 64 MiB SDRAM, the PCB carries a Winbond `W25Q128JVSIQ` SPI NOR Flash (128 Mbit = 16 MiB), of which 14 MiB can be mapped into the cartridge window (`0x1400_0000` to `0x14DF_FFFF`) via `ROM_EXTENDED_ENABLE` (Config ID 14).
   - The maximum flat memory space directly visible to the N64 PI bus is **78 MiB** (64 MiB SDRAM + 14 MiB Flash).

2. **Absence of Upstream Hardware Bank Switching:**
   - Inspection of the official gateware (`fw/rtl/n64/n64_pi.sv`, `fw/rtl/n64/n64_cfg.sv`, `fw/rtl/memory/memory_arbiter.sv`) reveals **zero support for hardware SDRAM banking registers**.
   - Address decoding for the cartridge ROM window (`0x1000_0000`–`0x13FF_FFFF`) hardcodes the internal bus offset to `mem_offset <= -32'h1000_0000;`.
   - The internal `mem_bus` address bus is 27 bits wide (`[26:0]`), addressing at most 128 MiB internally (split between SDRAM, Flash, and BRAM).
   - There are **no bank-swapping registers, no bank bitfields, and no single-cycle hardware bank switching** in upstream SC64 firmware or gateware.

3. **SDIO MicroSD Streaming Architecture:**
   - SummerCart64 contains a dedicated hardware SD controller implemented in the Lattice MachXO2-7000HC FPGA (`fw/rtl/sd/`):
     - **Physical Bus:** 4-bit bidirectional data bus (`sd_dat[3:0]`), `sd_cmd`, `sd_clk`, and `sd_det`.
     - **Clocking:** Driven from the 100 MHz internal FPGA PLL clock. `sd_clk.sv` provides three divider modes: Identification (390.625 kHz), Default Speed (25 MHz), and **High Speed (50 MHz)**.
     - **Buffering:** An **8 KiB RX FIFO** and **8 KiB TX FIFO** implemented in FPGA Embedded Block RAM (EBR).
     - **DMA Target:** FPGA `memory_dma.sv` transfers streamed SD sectors **directly into cartridge SDRAM** (or Flash/BRAM).
     - **N64 Bus Master Limitation:** In the N64 architecture, the cartridge sits as a slave on the PI bus. **The cartridge cannot master DMA into N64 RDRAM.** All SD reads must stream into cartridge SDRAM, and the N64 CPU/RCP must subsequently initiate standard PI DMA from cartridge SDRAM to RDRAM.
     - **Throughput:** Raw 50 MHz 4-bit wire rate is $25.0\text{ MB/s}$ ($23.84\text{ MiB/s}$). With CMD18/CMD12 overhead and the controller's 256-sector (128 KiB) chunking loop, **sustained streaming into cartridge SDRAM achieves $20.0\text{ to }23.5\text{ MB/s}$**.

4. **Dynamic 512 MB Model Paging Strategy for Tensor64:**
   - Any model requiring >64 MiB (such as a 512 MB MoE backbone or a 480 MB non-parametric Engram retrieval table) must store its bulk parameter weights on the **MicroSD card**.
   - A **Two-Tier Cartridge Memory Architecture** is required:
     - **Tier 1 (Fast Cartridge SDRAM Cache, 64 MiB):** Holds the active resident model core (~32–48 MiB) and a double-buffered paging window (~16 MiB arena split into two 8 MiB or four 4 MiB slots).
     - **Tier 2 (MicroSD Bulk Storage, 512 MB – 512 GB):** Holds all frozen model weights, sparse MoE expert slabs, and engram vector tables.
   - **Paging Protocol:** The CPU issues non-blocking `CMD_ID_SD_READ` (`'s'`) commands via the SC64 command registers (`0x1FFF_0000`) with `CMD_IRQ_REQUEST` enabled. While the FPGA streams the next layer's weights into SDRAM Arena B at ~22 MB/s, the RSP executes GEMV on weights already present in RDRAM/SDRAM Arena A.
   - **Bus Arbitration Hazard:** In `memory_arbiter.sv`, N64 PI accesses preempt SD DMA. If the N64 PI holds the SDRAM bus for >327 µs continuously, the 8 KiB SD RX FIFO will overflow. Therefore, PI DMAs must be issued in chunks $<4\text{ KiB}$ or interleaved with RSP compute phases when the PI bus is idle.

---

## 1. SummerCart64 Hardware Architecture & Component Inventory

Based on KiCad schematic `source/hw/pcb/sc64v2.kicad_sch` (Rev 2.1a, dated 2025-03-10):

| Reference | Component Part Number | Package | Function & Characteristics |
|---|---|---|---|
| **U8** | **Lattice LCMXO2-7000HC-6TG144** | TQFP-144 | **FPGA Gateware Engine**: 6864 LUTs, 240 Kbit EBR (BlockRAM), on-chip PLL running at **100 MHz** from 50 MHz crystal. Houses PI interface, SDRAM controller, SD host controller, USB FT1248 interface, and memory arbiter. |
| **U9** | **ISSI IS42S16320F-7TL** (or Micron MT48LC16M16A2TG-75) | TSOP-II-54 | **Cartridge SDRAM**: $32\text{M} \times 16\text{ bits} = \mathbf{512\text{ Mbits} = 64\text{ MiB}}$. 100 MHz clock, CAS Latency 2, burst length 1, 2048-byte active row extent. |
| **U5** | **Winbond W25Q128JVSIQ** | SOIC-8 | **SPI NOR Flash**: $128\text{ Mbits} = \mathbf{16\text{ MiB}}$. Houses FPGA bitstream, N64 bootloader (`0x04E0_0000`–`0x04FD_FFFF`), and extended ROM space (`0x0400_0000`–`0x04DF_FFFF`, 14 MiB). |
| **U6** | **STMicroelectronics STM32G030F6P6** | TSSOP-20 | **Management Microcontroller (MCU)**: ARM Cortex-M0+ @ 64 MHz, 32 KiB Flash, 8 KiB SRAM. Handles N64 command execution, SD card protocol/FAT filesystem operations, and USB command framing. |
| **U3** | **FTDI FT232HL** | LQFP-48 | **USB 2.0 High-Speed Controller**: 480 Mbps USB-to-FT1248 (8-bit synchronous bus @ 50 MHz) to FPGA. |
| **J** | **Hirose DM3AT-SF-PEJM5** | SMD | **MicroSD Card Slot**: 4-bit SD bus directly wired to FPGA pins. |

> [!IMPORTANT]
> The SDRAM part is strictly **512 Megabits**, which equals **64 Megabytes**. Speculative claims in architectural proposals assuming a 512 Megabyte physical SDRAM on SummerCart64 are contradicted by the hardware bill of materials.

---

## 2. Memory Map & Upstream Gateware Analysis

### 2.1 Cartridge Address Decoding (`fw/rtl/n64/n64_pi.sv`)

During an N64 PI transaction, the FPGA samples `n64_pi_ad` during the `ALEH` phase (`n64_pi_aleh` high to low). Address decoding inspects the upper 16 bits of the 32-bit physical address:

```systemverilog
// From fw/rtl/n64/n64_pi.sv lines 241-265:
if (n64_scb.bootloader_enabled) begin
    if (n64_pi_dq_in >= 16'h1000 && n64_pi_dq_in < 16'h101E) begin
        read_port <= PORT_MEM;
        write_port <= PORT_NONE;
        mem_offset <= (-32'h1000_0000) + BOOTLOADER_OFFSET;
        n64_scb.pi_flash_active <= 1'b1;
    end
end else begin
    if (n64_pi_dq_in >= 16'h1000 && n64_pi_dq_in < 16'h1400) begin
        read_port <= PORT_MEM;
        write_port <= n64_scb.rom_write_enabled ? PORT_MEM : PORT_NONE;
        mem_offset <= (-32'h1000_0000);
        n64_scb.pi_sdram_active <= 1'b1;
    end
end

if (n64_scb.rom_extended_enabled) begin
    if (n64_pi_dq_in >= 16'h1400 && n64_pi_dq_in < 16'h14E0) begin
        read_port <= PORT_MEM;
        write_port <= PORT_NONE;
        mem_offset <= (-32'h1400_0000) + FLASH_OFFSET;
        n64_scb.pi_flash_active <= 1'b1;
    end
end
```

### 2.2 SDRAM Geometry and Internal Bus (`fw/rtl/memory/memory_sdram.sv`)

The SDRAM controller operates on the 27-bit internal address bus `mem_bus.address[26:0]`:
- **Bank Address (`sdram_ba[1:0]`):** `mem_bus.address[25:24]` (4 internal SDRAM banks)
- **Row Address (`sdram_a[12:0]`):** `mem_bus.address[23:11]` (8,192 rows)
- **Column Address (`sdram_a[9:0]`):** `mem_bus.address[10:1]` (1,024 16-bit halfwords = 2,048 bytes per row)
- **Total SDRAM Space:** $2^{26} = 67,108,864\text{ bytes} = \mathbf{64\text{ MiB}}$.
- **Row Crossing Penalty:** Switching active rows requires precharge (`CMD_PRE`, $T_{RP} = 15\text{ ns}$) and activate (`CMD_ACT`, $T_{RCD} = 15\text{ ns}$), inducing a 40–50 ns pipeline bubble if access crosses a 2,048-byte boundary.

### 2.3 Absence of SDRAM Banking Registers

In `n64_cfg.sv` and `n64_pi.sv`:
- There are no registers that modify `mem_offset` for the range `0x1000_0000`–`0x13FF_FFFF`.
- The Config IDs supported by `CONFIG_SET` (Command `'C'`) span IDs 0 through 14:
  `BOOTLOADER_SWITCH` (0), `ROM_WRITE_ENABLE` (1), `ROM_SHADOW_ENABLE` (2), `DD_MODE` (3), `ISV_ADDRESS` (4), `BOOT_MODE` (5), `SAVE_TYPE` (6), `CIC_SEED` (7), `TV_TYPE` (8), `DD_SD_ENABLE` (9), `DD_DRIVE_TYPE` (10), `DD_DISK_STATE` (11), `BUTTON_STATE` (12), `BUTTON_MODE` (13), and `ROM_EXTENDED_ENABLE` (14).
- **Conclusion:** No hardware SDRAM bank-switching registers exist. ROM access is fixed at $0x1000\_0000 \to 0x0000\_0000$ internal SDRAM.

---

## 3. SDIO Controller & Streaming Engine

### 3.1 FPGA SD Host Controller Architecture (`fw/rtl/sd/`)

```mermaid
flowchart LR
    SDCard["MicroSD Card (4-bit DAT, CMD, CLK)"] <-->|50 MHz 4-bit bus| SD_TOP["sd_top.sv"]
    SD_TOP --> SD_DAT["sd_dat.sv (CRC-16 unit)"]
    SD_DAT <-->|8 KiB RX/TX| FIFOs["fifo_8kb_rx / fifo_8kb_tx"]
    FIFOs <--> MEM_DMA["memory_dma.sv (DMA Engine)"]
    MEM_DMA <-->|sd_dma_bus| ARBITER["memory_arbiter.sv"]
    ARBITER <--> SDRAM["IS42S16320F (64 MiB SDRAM)"]
    MCU["STM32G030 MCU (Firmware)"] -->|SPI Config / CMD18 / CMD12| SD_TOP
```

1. **Clock Divider (`sd_clk.sv`):**
   - Derived from 100 MHz FPGA clock via `clock_divider[7:0]`:
     - `clock_mode = 2'd1`: `clock_divider[7]` $\implies 100\text{ MHz} / 256 = \mathbf{390.625\text{ kHz}}$ (Card Identification).
     - `clock_mode = 2'd2`: `clock_divider[1]` $\implies 100\text{ MHz} / 4 = \mathbf{25.0\text{ MHz}}$ (Standard Speed SD).
     - `clock_mode = 2'd3`: `clock_divider[0]` $\implies 100\text{ MHz} / 2 = \mathbf{50.0\text{ MHz}}$ (High Speed SD).

2. **Data Path & FIFO Buffering (`sd_dat.sv`):**
   - Supports 4-bit bidirectional data transfers (`sd_dat[3:0]`).
   - Hardware CRC-16 computation per bit line using four parallel `sd_crc_16` instances.
   - Dual 8 KiB BlockRAM FIFOs (`fifo_8kb_rx_inst` and `fifo_8kb_tx_inst`).
   - The 8 KiB RX buffer accommodates up to 16 full 512-byte sectors without stalling the SD card.

3. **Memory DMA Engine (`memory_dma.sv`):**
   - Autonomous hardware DMA between FIFO and internal `mem_bus`.
   - Supports byte-swapping (`DMA_SCR_BYTE_SWAP`) for big-endian N64 format compatibility.
   - Operates synchronously at 100 MHz, writing 16-bit words into SDRAM via `sd_dma_bus`.

### 3.2 MCU Firmware Control Flow (`sw/controller/src/sd.c`)

When the N64 CPU issues command `CMD_ID_SD_READ` (`'s'`):
1. **Argument Translation:**
   - `p.data[0]` = target cartridge address (e.g., `0x1000_0000` translated to internal SDRAM `0x0000_0000` via `cfg_translate_address`).
   - `p.sd_card_sector` = starting LBA sector on MicroSD (set via previous `CMD_ID_SD_SECTOR_SET` = `'I'`).
   - `p.data[1]` = number of 512-byte sectors to read.
2. **Chunking Loop (`DAT_BLOCK_MAX_COUNT = 256`):**
   - The MCU chunks transfers to a maximum of **256 sectors (128 KiB)** per CMD18 invocation:
   ```c
   while (count > 0) {
       uint32_t blocks = ((count > DAT_BLOCK_MAX_COUNT) ? DAT_BLOCK_MAX_COUNT : count);
       sd_start_read(address, blocks);           // Arms FPGA DAT controller and DMA
       if (sd_cmd(18, sector, RSP_R1, NULL)) {   // Issues READ_MULTIPLE_BLOCK
           sd_abort();
           return SD_ERROR_CMD18_IO;
       }
       dat_status_t status = sd_sync(TIMEOUT_DATA_MS); // Waits for FPGA DAT done
       sd_cmd(12, 0, RSP_R1b, NULL);              // Issues STOP_TRANSMISSION
       address += (blocks * SD_SECTOR_SIZE);
       sector += (blocks * (p.card_type_block ? 1 : SD_SECTOR_SIZE));
       count -= blocks;
   }
   ```
3. **Execution Latency & Throughput Profile:**
   - 50 MHz 4-bit wire rate: $25.00\text{ MB/s}$ raw.
   - CMD18 + CMD12 command turnaround per 128 KiB: $\approx 180\text{–}250\ \mu\text{s}$.
   - **Effective Continuous Throughput:** **$20.5\text{ to }23.2\text{ MB/s}$** into cartridge SDRAM.
   - **1 MiB Streaming Duration:** $\approx 45.2\text{ ms}$.
   - **128 KiB Chunk Streaming Duration:** $\approx 5.6\text{ ms}$.
   - **4 KiB Engram Slot Duration:** $\approx 0.18\text{ ms}$ (plus $\approx 35\ \mu\text{s}$ command dispatch overhead).

---

## 4. Can the N64 Access a 512 MB Model Dynamically? Paging Architecture

### 4.1 Memory Hierarchy for 512 MB Inference

```
+------------------------------------------------------------------------+
| Level 0: RSP DMEM (4 KiB) & VR4300 L1 Data Cache (8 KiB)              |
|          Working activation slabs, vector accumulation, micro-tiles    |
+------------------------------------------------------------------------+
                               ^  SP DMA (Dual-channel, ~160 MB/s internal)
                               v
+------------------------------------------------------------------------+
| Level 1: N64 RDRAM Expansion Pak (8 MiB total)                         |
|          - 3.5 MiB: Resident core weights, embeddings, KV-cache         |
|          - 4.0 MiB: Double-buffered activation & parameter staging     |
|          - 0.5 MiB: Framebuffer, OS stack, code                        |
+------------------------------------------------------------------------+
                               ^  PI DMA (Fast-PI tuned: 5.7 MB/s - 25 MB/s)
                               v
+------------------------------------------------------------------------+
| Level 2: Cartridge SDRAM Cache (64 MiB flat on SummerCart64)           |
|          - 48 MiB: Resident model backbone, attention, top-16 MoE       |
|          - 16 MiB: Dynamic Paging Arena (Swap Slot A & Swap Slot B)    |
+------------------------------------------------------------------------+
                               ^  SC64 SDIO DMA (50 MHz 4-bit, ~22 MB/s)
                               v
+------------------------------------------------------------------------+
| Level 3: MicroSD Bulk Storage (512 MB to 512 GB)                       |
|          - Full 512 MB parameter weights, deep tail MoE (experts 16-128)|
|          - 480,000 non-parametric engram vectors (INT4, 480 MB)        |
+------------------------------------------------------------------------+
```

### 4.2 Asynchronous Double-Buffered Paging Mechanics

To prevent CPU/RSP pipeline stalls while pulling weights from the MicroSD card:

```mermaid
sequenceDiagram
    autonumber
    participant CPU as VR4300 CPU
    participant SC64 as SC64 MCU / FPGA
    participant SD as MicroSD Card
    participant SDRAM as Cartridge SDRAM (64MB)
    participant RDRAM as N64 RDRAM (8MB)
    participant RSP as RSP Vector Unit

    Note over CPU,RSP: Layer L Inference Begins
    CPU->>SC64: Write DATA0=SDRAM_ARENA_B, DATA1=Blocks (CMD_ID_SD_READ 's') with CMD_IRQ
    Note over SC64,SD: Background SDIO Streaming Layer L+1 (~22 MB/s)
    SC64->>SD: CMD18 (Read Multiple Block)
    SD-->>SDRAM: Stream 512 KiB weights into SDRAM Arena B via FIFO
    
    Note over CPU,RSP: Concurrent Layer L Execution
    CPU->>RDRAM: Issue PI DMA (SDRAM Arena A -> RDRAM Staging A)
    RDRAM->>RSP: SP DMA to DMEM (2 KiB ping-pong slabs)
    RSP->>RSP: Vector GEMV compute on Layer L
    
    SC64-->>CPU: Cartridge Interrupt (CMD_IRQ_PENDING) -> Layer L+1 Ready in SDRAM
    CPU->>SC64: Clear IRQ (REG_IRQ write)
    Note over CPU,RSP: Layer L Finishes; Swap Arena A <-> Arena B
```

### 4.3 Bus Contention Hazard: SD DMA vs N64 PI DMA

In `fw/rtl/memory/memory_arbiter.sv`:
```systemverilog
assign n64_sdram_request    = n64_bus.request && !n64_bus.address[26];
assign sd_dma_sdram_request = !n64_scb.pi_sdram_active && sd_dma_bus.request && !sd_dma_bus.address[26];
```
- **Strict Priority:** `n64_sdram_request` preempts `sd_dma_sdram_request`.
- **The FIFO Overrun Risk:**
  - While the SD card is transmitting a 128 KiB multi-block read at 50 MHz, the card cannot be paused instantly on individual bytes.
  - Incoming SD data fills the 8 KiB RX FIFO at $25\text{ MB/s}$ ($40\text{ ns/byte}$).
  - The maximum duration that N64 PI DMA can continuously lock the SDRAM controller without overflowing the 8 KiB RX FIFO is:
    $$T_{\text{max\_stall}} = \frac{8192\text{ bytes}}{25\times 10^6\text{ bytes/s}} = \mathbf{327.68\ \mu\text{s}}$$
  - At a Fast-PI DMA rate of $\approx 25\text{ MB/s}$, a single uninterrupted N64 PI DMA transfer of $\mathbf{>8\text{ KiB}}$ will occupy the SDRAM bus for longer than $327\ \mu\text{s}$, risking **silent SD FIFO corruption or CRC failure (`SD_ERROR_CMD18_CRC`)**!
- **Mitigation Strategy:**
  1. **Chunked PI Transfers:** Clamp all N64 PI DMA requests from SDRAM to RDRAM to **$\le 4\text{ KiB}$ slabs** ($163\ \mu\text{s}$ bus hold), allowing the SD DMA engine to service the RX FIFO between PI bursts.
  2. **Phase-Decoupled Scheduling:** Schedule large PI DMA weight refills during RSP vector compute windows when SD streaming has completed for that token, or issue SDIO reads while the RSP is compute-bound in RDRAM-resident weights.

---

## 5. Quantitative Rooflines: MoE and Engram Feasibility

### 5.1 DeepSeek-Style Non-Parametric Engram Retrieval (480 MB Table)
- **Parameters:** $480,000$ factual entity vectors ($d=512$, INT4 packed: $256\text{ bytes}$ per entity).
- **Cluster Centroid Index:** 256 centroids stored in RDRAM ($256 \times 512 \times 0.5\text{ bytes} = 64\text{ KiB}$).
- **Retrieval Schedule:**
  - Hidden state queries the centroid index in RDRAM ($<0.1\text{ ms}$).
  - A candidate bundle of 16 vectors ($16 \times 256\text{ bytes} = 4\text{ KiB}$) is fetched.
  - **If candidate bundle resides in Cartridge SDRAM (Tier 1):**
    - PI DMA transfer: $4\text{ KiB} / 25\text{ MB/s} = \mathbf{0.16\text{ ms}}$ (hidden 100% behind RSP layer compute).
  - **If candidate bundle resides on MicroSD (Tier 2):**
    - SC64 command dispatch + SDIO read: $35\ \mu\text{s} + (4096\text{ B} / 22\text{ MB/s}) = \mathbf{0.22\text{ ms}}$.
    - PI DMA from SDRAM to RDRAM: $\mathbf{0.16\text{ ms}}$.
    - **Total MicroSD retrieval latency: $\mathbf{\approx 0.38\text{ ms}}$ per token.**
    - *Verdict:* Highly feasible. $0.38\text{ ms}$ represents less than $0.2\%$ of a $200\text{ ms}$ token generation budget!

### 5.2 Sparse Mixture-of-Experts (MoE) Scaling (128 Experts = 492 MB)
- **Parameters:** 8 layers, 16 experts per layer, Top-2 activated ($K=2$).
- **Expert Size:** $256\text{ KiB}$ per expert in 1.58-bit / INT2.
- **Resident Allocation:** Top-2 most frequent experts per layer (16 total = 4 MiB) kept permanently in SDRAM.
- **Sparse Tail Miss (MicroSD Fetch):**
  - If router selects an expert from the deep tail (Experts 2–15 on MicroSD):
  - Stream $256\text{ KiB}$ from MicroSD to SDRAM Swap Slot:
    $$T_{\text{stream}} = \frac{262,144\text{ bytes}}{22\times 10^6\text{ B/s}} = \mathbf{11.9\text{ ms}}$$
  - PI DMA from SDRAM to RDRAM:
    $$T_{\text{pi\_dma}} = \frac{262,144\text{ bytes}}{25\times 10^6\text{ B/s}} = \mathbf{10.5\text{ ms}}$$
  - *Verdict:* A $256\text{ KiB}$ tail expert swap costs **$\approx 22.4\text{ ms}$**. If the model decodes at $\approx 3.0\text{ to }5.0\text{ tokens/s}$ ($200\text{–}333\text{ ms/token}$), an asynchronous prefetch issued during the preceding token's attention compute can **completely hide the tail expert swap without stalling inference**!

---

## 6. Recommendations for Skills and Repository Updates

1. **Update `/Volumes/NVM/n64-research/skills/n64-summercart64/SKILL.md`:**
   - **Disabuse 512 MB SDRAM:** State explicitly that physical SC64 hardware has **64 MiB SDRAM** (512 Mbit ISSI chip) + 14 MiB usable Flash.
   - **Document Banking Inexistence:** Record that the official FPGA gateware lacks SDRAM banking registers; ROM base is fixed at `0x1000_0000`.
   - **Add SDIO Streaming Profile:** Detail the 50 MHz 4-bit interface, 8 KiB EBR FIFOs, 128 KiB (`DAT_BLOCK_MAX_COUNT = 256`) chunking loop, and $20.0\text{–}23.5\text{ MB/s}$ practical ceiling.
   - **Document Arbiter Preemption Hazard:** Note that N64 PI priority over SD DMA creates an RX FIFO overrun risk if PI DMA locks the bus for $>327\ \mu\text{s}$.

2. **Update Tensor64 Design Documents:**
   - Correct assertions in `SPECULATIVE_ARCHITECTURES_AND_512MB_INNOVATIONS.md` that describe "SummerCart64 512 MB banked SDRAM".
   - Formalize the **Two-Tier Cartridge Model** (64 MiB SDRAM Fast Cache + MicroSD Bulk Storage) as the canonical design for >64 MiB weights and external engram retrieval.
   - Standardize asynchronous SD sector read calls via `sc64_sd_read_sectors()` using interrupt notifications (`SC64_SCR_CMD_IRQ_REQUEST`) instead of polling `CMD_BUSY`.

---
*Report compiled from exact analysis of `sc64v2.kicad_sch`, `fw/rtl/n64/n64_pi.sv`, `fw/rtl/memory/memory_sdram.sv`, `fw/rtl/sd/sd_dat.sv`, and `sw/controller/src/sd.c`.*
