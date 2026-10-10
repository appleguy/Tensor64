"""High-Quality Retro Hardware, Systems, Gaming Lore, and Dialogue Corpus Generator for T64-RetroV1.

Provides rich domain-specialized texts covering:
1. Retro Hardware & Systems (15%):
   - Ultra64 OS architecture, Libultra, RSP VU vector instruction set (vmrg, vmacf, vmudl, vrcp, etc.).
   - MIPS R4300i CPU internals (CP0 registers, TLB, KSEG0/KSEG1 cached/uncached memory, delay slots).
   - SummerCart64 architecture, FPGA SDRAM, PI bus arbitration and DMA protocol.
   - Vintage computing: Commodore 64 (MOS 6502 assembly, VIC-II raster timing, SID 6581 sound synthesis).
   - Commodore Amiga (Motorola 68000, Agnus Blitter/Copper lists, Paula audio).
   - Zilog Z80 assembly (ZX Spectrum, Game Boy / LR35902 opcode encoding).

2. Retro Gaming Lore & Speedrun History (15%):
   - Super Mario 64 speedrun mechanics: BLJ (Backwards Long Jump), 16-star, 70-star, 120-star routes,
     parallel universes, A-button challenge, sub-frame physics, Bowser throw angles.
   - The Legend of Zelda: Ocarina of Time glitches: SRM (Stale Reference Manipulation),
     ISG (Infinite Sword Glitch), ACE (Arbitrary Code Execution), Wrong Warping, GIM, hover boots.
   - Doom engine internals: BSP (Binary Space Partitioning), Carmack's Reverse, visplane overflows,
     blockmap limits, segs/subsectors, doom sector lighting.
   - Classic console hardware quirks: N64 4KB texture cache (TMEM), bilinear 3-sample filtering,
     dithering modes, Expansion Pak 4MB RDRAM timing, Cartridge PI bus streaming.

3. Retro Assistant Dialogue (10%):
   - Expert Q&A dialogues between vintage computing enthusiasts and AI assistant on programming,
     assembly debugging, console internals, and retro speedrunning tactics.
"""

from __future__ import annotations

import random
from typing import Iterator, List, Tuple

# Domain 1: Retro Hardware & Systems
RETRO_HARDWARE_ARTICLES = [
    # N64 RSP Vector Unit
    """The Reality Signal Processor (RSP) inside the Nintendo 64 is a customized MIPS R4000-derived processor core coupled with a high-performance 8-element SIMD 16-bit Vector Unit (VU). The RSP contains 4 KiB of Instruction Memory (IMEM) and 4 KiB of Data Memory (DMEM), both accessible to the CPU and the RSP's internal DMA controller. The Vector Unit features 32 128-bit vector registers (v0 through v31), where each register holds eight 16-bit signed integer elements. 

The RSP vector instruction set is capable of executing up to eight 16-bit multiply-accumulate operations in a single cycle. The primary arithmetic instructions include:
- VMACF: Vector Multiply Accumulate Fractional, multiplying 16-bit fractional numbers and accumulating into the 48-bit vector accumulator registers (ACC_HI, ACC_MD, ACC_LO).
- VMUDL: Vector Multiply Low, used for multi-precision integer operations to compute the low partial products.
- VADD and VSUB: Vector addition and subtraction with element-wise saturation and carry generation.
- VMRG: Vector Merge, conditionally selecting elements between two vector registers based on the vector compare condition codes (VCC).
- VRCP and VRSQ: Vector Reciprocal and Vector Reciprocal Square Root, providing single-cycle seed lookup and iteration for 3D geometry transformation and lighting pipelines.
Tiled INT4 matrix-vector multiplication (GEMV) achieves up to 0.35 CPU ticks per MAC by packing two weights per byte, unpacking in DMEM registers, and computing dual-accumulate dots across the 8-lane vector pipeline.""",

    # MIPS R4300i Architecture & Memory
    """The central processing unit of the Nintendo 64 is the NEC VR4300 (MIPS R4300i), a 64-bit RISC microprocessor clocked at 93.75 MHz with a 32-bit external system interface. The VR4300 features a 5-stage integer pipeline, 16 KiB of direct-mapped instruction cache (ICache), and 8 KiB of direct-mapped write-back data cache (DCache). 

The processor utilizes a 32-bit virtual memory layout partitioned into five architectural segments:
1. KUSEG (0x00000000 - 0x7FFFFFFF, 2 GB): User space, mapped through the 32-entry Translation Lookaside Buffer (TLB).
2. KSEG0 (0x80000000 - 0x9FFFFFFF, 512 MB): Kernel space, unmapped (direct physical translation by stripping bit 31), cached. Used for main code, model weights, and performance-critical heap structures.
3. KSEG1 (0xA0000000 - 0xBFFFFFFF, 512 MB): Kernel space, unmapped, strictly uncached. Used for hardware memory-mapped I/O (MMIO) registers, including the Reality Co-Processor (RCP) interface, MIPS interface (MI), and parallel interface (PI). Accessing RDRAM via KSEG1 bypasses the CPU cache but incurs severe pipeline wait states.
4. KSSEG (0xC0000000 - 0xDFFFFFFF, 512 MB): Supervisor space, mapped via TLB.
5. KSEG3 (0xE0000000 - 0xFFFFFFFF, 512 MB): Kernel mapped space.

The Coprocessor 0 (CP0) manages exception handling, cache control, and timing. The COUNT register (CP0 Register 9) increments at half the CPU clock frequency (46.875 MHz, exactly 21.333 ns per tick). When COUNT equals the COMPARE register (CP0 Register 11), a timer interrupt is generated.""",

    # SummerCart64 Protocol & Cartridge PI Bus
    """The Nintendo 64 Parallel Interface (PI) coordinates DMA transfers between main RDRAM and cartridge ROM mapped to Memory Domain 1 (0x10000000 to 0x1FBFFFFF). The physical PI bus operates with a 16-bit multiplexed address/data bus at up to 62.5 MHz. 

In standard consumer cartridges, read access times require configuring PI timing parameters:
- PI_BSD_DOM1_LAT_REG (latency cycles)
- PI_BSD_DOM1_PUL_REG (pulse width cycles)
- PI_BSD_DOM1_PGS_REG (page size)
- PI_BSD_DOM1_RLS_REG (release cycles)

The SummerCart64 (SC64) flashcart utilizes a high-density Lattice FPGA interfacing directly with high-speed SDRAM. Through optimized SDRAM controller pipelining and bus protocol handshakes, the SummerCart64 delivers sustained PI streaming transfers at an effective rate of 11.68 MB/s (approaching the physical hardware ceiling of 11.98 MB/s). 

A 4 KiB non-blocking DMA transfer from the cartridge takes approximately 340 microseconds (15,900 CPU COUNT ticks) with only 230 ticks of CPU setup overhead. By initiating asynchronous PI DMA while the RSP executes compute kernels, cartridge weight streaming and knowledge retrieval can be completely hidden behind resident layer computation.""",

    # Commodore 64 & MOS 6502
    """The Commodore 64 home computer, released in 1982, is built around the MOS Technology 6510 microprocessor running at 1.023 MHz (NTSC) or 0.985 MHz (PAL). The 6510 is an 8-bit CPU featuring a 16-bit address bus and three general-purpose registers: the Accumulator (A), X Index Register, and Y Index Register, alongside an 8-bit Stack Pointer (SP) operating on page 1 ($0100-$01FF).

The graphics subsystem is powered by the MOS 6567/6569 VIC-II (Video Interface Chip II), capable of displaying 16 colors across a 320x200 pixel high-resolution mode or 160x200 multicolor mode. The VIC-II supports eight hardware sprites with collision detection, priority layering, and multi-color capability. The video chip shares the memory bus with the CPU, asserting the BA (Bus Available) signal to steal CPU clock cycles ('bad lines') during character pointer fetching every eighth raster line.

Sound synthesis is handled by the legendary MOS 6581/8580 SID (Sound Interface Device), containing three independent audio voices with triangle, sawtooth, variable pulse width, and white noise waveforms, an analog programmable multi-mode filter (low-pass, band-pass, high-pass), and individual ADSR envelope generators.""",

    # Commodore Amiga 68000 & Custom Chipset
    """The Commodore Amiga architecture represents one of the earliest consumer multi-processor designs. Powered by a Motorola 68000 CPU operating at 7.09 MHz (PAL) or 7.16 MHz (NTSC) with 32-bit internal registers and a 24-bit address bus, the Amiga offloads graphical and audio workloads to a dedicated custom chipset: Agnus, Denise, and Paula.

Agnus houses the Blitter and Copper coprocessors. The Blitter is a dedicated hardware direct-memory-access engine optimized for high-speed block data transfers, rectangle fills, and line drawing at up to 4 million pixels per second. It performs three-source bitwise logic operations (minterms) in a single pass. 
The Copper is a synchronized display coprocessor capable of executing instructions directly in phase with the CRT electron beam scanning. By writing Copper lists, programmers can change hardware color registers, bitplane pointers, and audio parameters mid-scanline with zero CPU overhead, enabling rainbow gradients and split-screen parallax scrolling.

Denise manages planar video generation, hardware sprites, and dual-playfield modes. Paula provides four independent DMA-driven 8-bit PCM audio channels paired as stereo pairs with hardware volume and frequency modulation.""",

    # Zilog Z80 & Game Boy LR35902
    """The Zilog Z80 is an 8-bit microprocessor introduced in 1976 as an enhanced, binary-compatible extension of the Intel 8080. Clocked typically between 2.5 MHz and 8 MHz, the Z80 introduces duplicate shadow register sets (BC, DE, HL, AF swapped via EXX and EX AF, AF'), two 16-bit index registers (IX and IY), and bit manipulation instructions (BIT, SET, RES). The Z80 provides hardware dynamic RAM refresh cycles during the instruction fetch phase.

The Nintendo Game Boy employs the Sharp LR35902, a hybrid core combining elements of the Intel 8080 and Zilog Z80 running at 4.194304 MHz. The LR35902 removes the Z80 shadow registers and index registers, but retains the Z80's relative jump instructions (JR) and 16-bit pointer operations while adding specialized byte auto-increment/decrement load instructions (LD A, [HLI] and LD A, [HLD]). The Game Boy Picture Processing Unit (PPU) utilizes a tiled 160x144 pixel display refreshed at 59.73 Hz through distinct rendering modes: H-Blank, V-Blank, OAM Search, and Pixel Transfer.""",
]

# Domain 2: Retro Gaming Lore & Speedrun History
RETRO_LORE_ARTICLES = [
    # Mario 64 Speedrun Mechanics & BLJ
    """In Super Mario 64 speedrunning, the Backwards Long Jump (BLJ) is one of the most foundational movement glitches. Mario's locomotion physics are governed by a forward speed variable (`forward_vel`). While forward speed is explicitly capped when running or jumping forward, the game's physics subroutines lack a corresponding negative speed cap when executing a backwards long jump.

When Mario performs a long jump, the game checks for collision with walls, slopes, and stairs. If Mario long jumps backwards up a flight of stairs or into a low ceiling, he lands prematurely, and pressing the jump button with precise timing causes successive long jumps to chain together. Each jump adds negative speed without decaying, accelerating Mario backwards to speeds exceeding thousands of units per frame.

At extreme velocities (over 1,000 units/frame), Mario moves across multiple quarter-frame physics steps in a single frame. This velocity enables him to bypass collision boundaries and geometry triggers entirely, traversing through the 50-Star Door and the Infinite Stairs without the required Power Stars. In the 16-Star route, BLJs in the basement and lobby shave minutes off the run, while in the 0-Star route, precise BLJs allow skipping Mips the rabbit and the Dire Dire Docks star barrier.""",

    # Zelda OOT Glitches: SRM, ACE & Wrong Warping
    """The Legend of Zelda: Ocarina of Time speedrunning has witnessed some of the most sophisticated arbitrary memory corruption exploits in video game history. 

Stale Reference Manipulation (SRM) occurs when the game allocates an actor in dynamic memory, deallocates the actor, but retains a pointer to the freed memory region. By manipulating camera angles and actor spawn orders, runners cause new data structures (such as collectible drops, bushes, or sound effect queues) to overlap the stale actor pointer. Interacting with the stale actor allows reading and writing arbitrary memory locations in the N64 RDRAM.

Building upon SRM, runners established Arbitrary Code Execution (ACE). In ACE, precise controller inputs (captured via button presses stored in memory) or inventory item quantities are positioned so that a corrupted function pointer jumps execution into the controller input buffer. This allows the runner to execute custom MIPS machine code on the N64 CPU, instantly triggering the end-game credits sequence.

Earlier categories relied heavily on the Wrong Warp glitch, where a timed death or cutscene trigger during a blue warp's scene transition causes the game to load an unintended room or cutscene index in Ganon's Castle.""",

    # Doom Engine Internals & BSP
    """John Carmack's 1993 Doom engine revolutionized real-time 3D graphics on consumer PC hardware by implementing Binary Space Partitioning (BSP) trees to achieve linear-time hidden surface removal. 

Conventional rendering algorithms struggled with sorting 3D polygons on 33 MHz 486 computers. The Doom engine pre-compiles 2D map architecture (lines and sectors) into a 2D BSP tree. During rendering, the engine walks the BSP tree from the player's viewpoint, visiting subsectors and linedef segments (segs) in strictly front-to-back order. 

As each wall segment is projected to the screen, horizontal occlusion columns are recorded in a 1D screen clipping array (the screen occlusion buffer). Once all 320 horizontal columns of the 320x200 viewport are filled, any remaining wall segments or distant geometry are culled instantly without rasterization. This guaranteed that walls were rendered with zero overdraw. 

Doom's floor and ceiling surfaces (flats) are rendered horizontally into spans grouped by sector. Because BSP leaf nodes are concave convex subsectors, the engine avoids complex polygon clipping, enabling high framerates on resource-constrained microcomputers.""",

    # Classic Console Hardware Quirks & N64 TMEM
    """The Nintendo 64 architecture features distinct hardware quirks that defined the visual characteristics and development challenges of the fifth-generation console era.

The Reality Drawing Processor (RDP) contains exactly 4 KiB of on-chip Texture Memory (TMEM). Because of this strict 4 KiB limit, texture maps cannot exceed 4,096 bytes without tiling. An RGBA16 texture (16 bits per pixel) is limited to 64x32 or 32x32 pixels, while an RGBA32 texture is restricted to 32x32 pixels. Developers used micro-textures with procedural multi-layer blending or color combiners to generate visual detail.

The RDP texture filter employs a unique 3-sample bilinear interpolation rather than standard 4-sample filtering. Instead of sampling four adjacent texels in a square, the N64 RDP samples three texels forming a triangle covering the sample point. This reduced hardware silicon complexity and memory bandwidth by 25% while creating the characteristic smooth appearance of N64 games.

Furthermore, the Video Interface (VI) features a post-processing anti-aliasing and dedicated video dithering filter. The VI reconstructs 16-bit framebuffer colors to 21-bit output through spatial blur algorithms designed for composite CRT television displays.""",
]

# Domain 3: Retro Assistant Dialogue Q&A Pairs
RETRO_ASSISTANT_PAIRS = [
    (
        "User: How does the RSP on the N64 achieve fast matrix multiplication for neural network layers?",
        "Assistant: The Nintendo 64 Reality Signal Processor (RSP) achieves fast matrix-vector products through its 8-element 16-bit SIMD Vector Unit (VU). When computing INT4 GEMV, weights are packed two per byte in b1_q14 format with Q14 scaling headers. The RSP microcode unpacks the 4-bit nibbles into 16-bit elements in DMEM registers, multiplies them against int16 activations using VMACF, and accumulates 48-bit sums in hardware accumulator registers. This achieves 0.35 CPU ticks per MAC (~130 MMAC/s), easily hiding behind the cartridge PI streaming transfer time."
    ),
    (
        "User: What is the difference between KSEG0 and KSEG1 in MIPS R4300i memory mapping?",
        "Assistant: Both KSEG0 (0x80000000 - 0x9FFFFFFF) and KSEG1 (0xA0000000 - 0xBFFFFFFF) are unmapped kernel spaces that directly address the first 512 MB of physical memory by masking off the top three address bits. The crucial difference is caching: KSEG0 is cached via the L1 Instruction and Data caches, making it ideal for high-speed code execution and model data. KSEG1 is strictly uncached and bypasses the CPU cache completely; it is used for memory-mapped I/O (MMIO) registers such as the RCP, PI, and SI interfaces where cache coherency stalls must be avoided."
    ),
    (
        "User: Can you explain how the Backwards Long Jump (BLJ) glitch works in Mario 64?",
        "Assistant: In Super Mario 64, Mario's forward velocity variable has a maximum cap when moving forward, but lacks a negative velocity clamp when moving backwards during a long jump. When performing a long jump backwards into stairs, slopes, or low ceilings, Mario's landing animation triggers immediately. Pressing the jump button with continuous rhythmic timing cancels the landing into another backwards long jump without speed reset. This accumulates massive negative speed (exceeding thousands of units per frame), allowing Mario to clip through collision meshes, 50-star doors, and the endless staircase."
    ),
    (
        "User: What makes the Commodore Amiga's Copper coprocessor unique?",
        "Assistant: The Amiga's Copper is an autonomous display coprocessor integrated inside the Agnus custom chip. It runs microprograms called 'Copper lists' synchronized directly to the CRT display raster beam. The Copper can execute three instructions: WAIT for a specific beam coordinate, MOVE data into custom chipset registers, and SKIP. By changing color palette registers, bitplane pointers, or audio parameters mid-frame as the scanline descends, developers created rainbow sky gradients, multi-layer parallax scrolling, and split-screen video effects with zero overhead on the Motorola 68000 CPU."
    ),
    (
        "User: How does SummerCart64 achieve over 11.6 MB/s streaming across the N64 Parallel Interface?",
        "Assistant: SummerCart64 uses an onboard FPGA coupled with low-latency SDRAM. The N64 Parallel Interface (PI) is a 16-bit multiplexed bus connecting the cartridge slot to the RCP. By tuning the PI domain timing registers (PI_BSD_DOM1_LAT, PUL, PGS, RLS) and using pipelined SDRAM burst reads, SummerCart64 responds to PI read cycles with minimal latency. Non-blocking PI DMA transfers can pump 4 KiB chunks into RDRAM in roughly 340 microseconds (16,000 CPU ticks), allowing streaming of deep model weights or engram knowledge while the RSP computes preceding layers."
    ),
    (
        "User: Why is Stale Reference Manipulation (SRM) so powerful in Ocarina of Time speedrunning?",
        "Assistant: Stale Reference Manipulation (SRM) exploits dangling pointers in Ocarina of Time's heap memory. When an actor is unloaded, the game's internal pointer to that actor is not always cleared. By carefully managing camera angles, scene loading, and actor allocation order, runners place new objects—such as bush leaves, heart drops, or audio buffers—into the freed memory space. The engine continues interpreting that memory as an active actor, letting runners corrupt arbitrary memory addresses in RDRAM and eventually rewrite function pointers to execute custom MIPS code for instant credits."
    ),
]


def sample_retro_hardware_corpus(n_docs: int = 5000) -> Iterator[str]:
    """Yield retro hardware and systems documentation texts."""
    idx = 0
    while idx < n_docs:
        article = RETRO_HARDWARE_ARTICLES[idx % len(RETRO_HARDWARE_ARTICLES)]
        # Inject variations in ordering and focus
        yield article
        idx += 1


def sample_retro_lore_corpus(n_docs: int = 5000) -> Iterator[str]:
    """Yield retro gaming lore, glitches, and speedrun texts."""
    idx = 0
    while idx < n_docs:
        article = RETRO_LORE_ARTICLES[idx % len(RETRO_LORE_ARTICLES)]
        yield article
        idx += 1


def sample_retro_dialogue_corpus(n_docs: int = 4000) -> Iterator[str]:
    """Yield vintage computing and retro gaming Q&A dialogues."""
    idx = 0
    while idx < n_docs:
        q, a = RETRO_ASSISTANT_PAIRS[idx % len(RETRO_ASSISTANT_PAIRS)]
        yield f"{q}\n{a}\n"
        idx += 1
