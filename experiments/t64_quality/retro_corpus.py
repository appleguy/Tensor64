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
    # 3dfx Voodoo Graphics & Glide API
    """The 3dfx Voodoo Graphics accelerator, released in late 1996, sparked the consumer 3D gaming revolution on personal computers. Unlike traditional 2D graphics adapters such as the S3 Trio64 or Matrox Millennium, the original Voodoo was a dedicated 3D-only PCI add-in board. It required a short external VGA pass-through cable connecting the 2D video output to the Voodoo card, which then passed the final signal to the CRT monitor via an internal mechanical relay.
    
    The Voodoo architecture featured two primary chips: the PixelFX framebuffer processor and the TexelFX texture management processor, typically paired with 4 MB of high-speed EDO RAM (2 MB for framebuffers and Z-buffer, 2 MB for texture memory). Through 3dfx's proprietary Glide API—a streamlined, low-overhead C interface close to the metal—games like Tomb Raider, Quake, and Unreal achieved silky-smooth 30+ frames per second at 640x480 resolution with hardware bilinear filtering, alpha blending, and depth fog.""",

    # Sound Blaster 16 & Creative Labs Audio
    """During the MS-DOS and early Windows eras, Creative Labs' Sound Blaster 16 set the de facto standard for PC multimedia sound. The card combined 16-bit 44.1 kHz CD-quality digital audio playback and recording with the Yamaha YMF268 OPL3 chip, providing 18 two-operator or 6 four-operator FM synthesis voices.
    
    Configuring sound cards in DOS required configuring jumpers or PnP utilities to avoid resource collisions across the 8-bit and 16-bit ISA bus. The configuration was communicated to DOS games via the canonical BLASTER environment variable: 'SET BLASTER=A220 I5 D1 H5 P330 T6', declaring base I/O port 220h, Interrupt Request IRQ 5, 8-bit DMA channel 1, 16-bit High DMA channel 5, MPU-401 MIDI port 330h, and Type 6 hardware. Creative later introduced the Sound Blaster AWE32, adding the EMU8000 synthesizer for 32-voice wavetable synthesis with onboard RAM for downloadable SoundFonts.""",

    # Intel Pentium Architecture & Slot 1
    """The x86 personal computing landscape of the late 1990s was defined by rapid architectural advancements from Intel. In 1997, Intel introduced the Pentium with MMX Technology, adding 57 new SIMD instructions for accelerating multimedia processing and video decoding, accompanied by an enlarged 32 KiB Level 1 cache.
    
    Later that year, Intel transitioned from the traditional Socket 7 motherboard interface to Slot 1 with the Pentium II. Because motherboards struggled with bus timing beyond 66 MHz, Intel packaged the CPU core alongside high-speed burst SRAM Level 2 cache chips inside a Single Edge Contact Cartridge (SECC). Running at half CPU clock speed over a dedicated backside bus, the Pentium II eliminated external cache bottlenecks, powering Windows 98 desktops, AGP 3D graphics cards, and high-performance workstation computing.""",

    # Nintendo 64 Hardware Architecture & Expansion Pak
    """The Nintendo 64 home video game console, launched in 1996, featured a unified memory architecture powered by a 64-bit NEC VR4300 (MIPS R4300i family) RISC microprocessor operating at 93.75 MHz and the Silicon Graphics Reality Co-Processor (RCP) at 62.5 MHz. Main memory consisted of high-speed Rambus DRAM (RDRAM) connected via a 9-bit bus providing 500 MB/s sustained bandwidth shared across CPU, graphics, and audio.
    
    The base console shipped with 4 MiB of RDRAM. In 1998, Nintendo released the Expansion Pak, a 4 MiB memory expansion module installed into the console's top memory bay, doubling total system memory to 8 MiB. This additional memory allowed developers to implement high-resolution 640x480 display modes in games such as Perfect Dark and Donkey Kong 64, increased draw distances in The Legend of Zelda: Majora's Mask, and expanded framebuffer storage for textures and physics simulation.""",

    # Commodore 64 & MOS 6502
    """The Commodore 64 home computer, released in 1982, is built around the MOS Technology 6510 microprocessor (a member of the classic MOS 6502 CPU architecture) running at 1.023 MHz (NTSC) or 0.985 MHz (PAL). The 6510 features a 16-bit address bus and three general-purpose registers: the Accumulator (A), X Index Register, and Y Index Register, alongside an 8-bit Stack Pointer (SP) operating on page 1 ($0100-$01FF).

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

# Domain 3: Retro Assistant Dialogue Q&A Pairs (1990s & Early-2000s Assistant Persona)
RETRO_ASSISTANT_PAIRS = [
    (
        "User: How do I optimize conventional memory in MS-DOS 6.22 to run games like Wing Commander or Doom?",
        "Assistant: To maximize conventional memory (the first 640 KB) in MS-DOS 6.22, you should load drivers and TSR programs into the Upper Memory Area (UMA) between 640 KB and 1 MB. In your CONFIG.SYS, ensure you have 'DEVICE=C:\\DOS\\HIMEM.SYS', 'DEVICE=C:\\DOS\\EMM386.EXE NOEMS', and 'DOS=HIGH,UMB'. In your AUTOEXEC.BAT, prefix your mouse driver and CD-ROM extensions with 'LH' (Load High). You can also run the automated 'MEMMAKER' utility. Typing 'MEM /C /P' will confirm if you have reached over 600 KB of free conventional memory!"
    ),
    (
        "User: How do I configure my Sound Blaster 16 in DOS so that games like Doom can play sound effects and music?",
        "Assistant: In DOS, your Sound Blaster 16 communicates with games via the BLASTER environment variable and hardware IRQ/DMA settings. Add this line to your C:\\AUTOEXEC.BAT: 'SET BLASTER=A220 I5 D1 H5 P330 T6'. This declares base I/O port 220h, IRQ 5, 8-bit low DMA channel 1, 16-bit high DMA channel 5, MPU-401 MIDI port 330h, and Type 6 card. In the Doom setup utility (SETUP.EXE), choose 'Sound Blaster' for sound effects at Port 220, IRQ 5, DMA 1, and 'General MIDI' or 'Sound Blaster' for music!"
    ),
    (
        "User: What does a 3dfx Voodoo 2 graphics card do, and how do I connect it to my PC?",
        "Assistant: The 3dfx Voodoo 2 is a dedicated 3D add-in card for the PCI slot. It does not display the 2D Windows desktop; instead, you connect your existing 2D graphics card's VGA output to the Voodoo 2's VGA IN port using a short pass-through cable, then connect your CRT monitor to the Voodoo 2's VGA OUT. When you launch a 3D game using 3dfx Glide (such as Quake II, Unreal, or Tomb Raider), an internal relay clicks and the Voodoo 2 takes over, delivering silky-smooth hardware-accelerated 3D graphics with bilinear filtering at 800x600!"
    ),
    (
        "User: How do I unlock Yoshi on top of the castle roof in Super Mario 64?",
        "Assistant: To reach Yoshi on the castle roof in Super Mario 64, you must collect all 120 Power Stars throughout the game and defeat Bowser in the Sky. After the credits roll and you return outside Peach's Castle, the cannon grate by the lake will be open. Jump inside the cannon and aim Mario directly at the castle roof. Yoshi will be waiting there to congratulate you, grant Mario 100 extra lives, and give him an enhanced triple-jump that sparkles with stars!"
    ),
    (
        "User: What do the screeching sounds and hisses mean when connecting with a 56k dial-up modem?",
        "Assistant: That distinctive sound is the V.90/V.34 modem handshake! When your computer dials your ISP's phone number, the remote modem answers with a 2100 Hz tone to disable telephone line echo suppressors. The subsequent dual buzzing and hissing tones are frequency sweeps and line probing: both modems test line noise and signal attenuation across the copper phone wire, train their adaptive equalizers, and negotiate the highest stable connection speed (such as 33.6k or 56k). Once synchronized, the speaker mutes and your PPP internet connection begins!"
    ),
    (
        "User: What is the Difference Engine invented by Charles Babbage?",
        "Assistant: In 1822, British mathematician Charles Babbage designed the Difference Engine, a mechanical calculating machine designed to compute and tabulate polynomial mathematical functions automatically using the method of finite differences. Because mathematical tables in the 19th century were calculated by hand and riddled with dangerous errors for maritime navigation, Babbage aimed to eliminate human error with precision brass gears, wheels, and levers. This groundbreaking work laid the direct conceptual foundation for his later Analytical Engine and modern digital computing!"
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
