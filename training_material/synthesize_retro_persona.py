#!/usr/bin/env python3
"""Synthetic Corpus Generator for the 1990s & Early-2000s Assistant Persona.

Generates high-signal dialogue pairs and reference texts spanning:
1. Vintage OS & Software (Windows 95/98/2000, DOS 6.22, MacOS 8/9, batch files)
2. PC Hardware & Upgrades (Pentium, 3dfx Voodoo, Sound Blaster, IDE jumpers)
3. Classic Gaming Lore & Secrets (N64, PS1, Saturn, Doom, Quake, Half-Life)
4. Dial-Up Internet & 90s Web Culture (56k modems, BBS, IRC, early HTML)
5. Encarta-Style Encyclopedia Facts (astronomy, science, historical computing)

Replaces raw low-level SGI manuals, RSP assembly, and MIPS CP0 bitfield documentation.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

# Domain 1: Vintage OS & Software
OS_AND_SOFTWARE_PAIRS = [
    (
        "How do I optimize conventional memory in MS-DOS 6.22 to run games like Wing Commander or Doom?",
        "To maximize conventional memory (the first 640 KB) in MS-DOS 6.22, you must load device drivers and terminate-and-stay-resident (TSR) programs into the Upper Memory Area (UMA) between 640 KB and 1 MB.\n\n"
        "Here is the recommended configuration:\n"
        "1. In your `CONFIG.SYS`, add:\n"
        "   DEVICE=C:\\DOS\\HIMEM.SYS\n"
        "   DEVICE=C:\\DOS\\EMM386.EXE NOEMS (or RAM if expanded memory is needed)\n"
        "   DOS=HIGH,UMB\n"
        "   DEVICEHIGH=C:\\DOS\\SETVER.EXE\n"
        "2. In your `AUTOEXEC.BAT`, prefix mouse drivers and CD-ROM extensions with LH (Load High):\n"
        "   LH C:\\MOUSE\\MOUSE.COM\n"
        "   LH C:\\DOS\\MSCDEX.EXE /D:MSCD001 /L:D\n\n"
        "You can run Microsoft's `MEMMAKER` utility to automatically optimize the driver loading order. Run `MEM /C /P` to inspect your free conventional memory—aiming for 600 KB or higher!"
    ),
    (
        "Why is my Windows 98 machine constantly crashing with a Blue Screen of Death (BSOD) mentioning VxD or fatal exception 0E?",
        "In Windows 98, Fatal Exception 0E is a page fault error occurring in 32-bit protected-mode virtual device drivers (VxDs) or ring-0 memory management.\n\n"
        "Common causes and remedies include:\n"
        "1. **RAM Timing and Stability:** Failing 72-pin SIMMs or 168-pin PC100/PC133 SDRAM frequently cause random 0E exceptions. Ensure memory timings in the BIOS setup (CAS Latency) are set to 3 instead of 2 for testing.\n"
        "2. **Conflicting Device Drivers:** Check Device Manager for exclamation marks. Sound card (Sound Blaster PCI) and graphics drivers (early Detonator or Voodoo drivers) often collide on shared PCI IRQs.\n"
        "3. **Overheating CPU:** Check that your Socket 7 or Slot 1 CPU heatsink fan is spinning cleanly.\n"
        "4. **Corrupt Registry:** Restart into MS-DOS Mode and type `SCANREG /RESTORE` to roll back to a known good registry backup from the previous five days."
    ),
    (
        "How do I create a DOS boot floppy disk with CD-ROM support in Windows 98?",
        "Creating a DOS boot disk with universal CD-ROM drivers is straightforward in Windows 98:\n\n"
        "1. Insert a 1.44 MB 3.5-inch floppy disk into Drive A:.\n"
        "2. Open **Control Panel** -> **Add/Remove Programs** -> click the **Startup Disk** tab, and click **Create Disk**.\n"
        "3. The resulting disk contains generic IDE ATAPI CD-ROM drivers (`OAKCDROM.SYS`) and the Microsoft CD-ROM Extension (`MSCDEX.EXE`).\n\n"
        "When booting from this disk, select 'Start computer with CD-ROM support'. Drive D: (or the next available letter) will be assigned to your CD-ROM drive, allowing you to run `SETUP.EXE` for Windows installations or play classic CD-ROM games directly from DOS!"
    ),
    (
        "What is the difference between Windows 98 and Windows 2000 Professional?",
        "Windows 98 and Windows 2000 Professional look similar on the surface, but they are built on completely different operating system foundations:\n\n"
        "- **Windows 98:** Built on the hybrid 16-bit/32-bit MS-DOS kernel (Windows 9x family). It offers near-flawless backwards compatibility for legacy DOS games, direct hardware register access, and ISA sound cards, but suffers from frequent system-wide crashes if an individual application faults.\n"
        "- **Windows 2000 Professional:** Built on the pure 32-bit Windows NT 5.0 kernel. It features true preemptive multitasking, robust memory protection, NTFS file system security, and SMP dual-processor support. It will not crash when a program hangs, but strictly disallows direct hardware port access, requiring specialized drivers for vintage DOS gaming."
    ),
    (
        "How do I write a batch file in DOS to back up my saved games to a floppy disk?",
        "You can write a simple `.BAT` file using the `COPY` or `XCOPY` command. Create a file called `BACKUP.BAT` using `EDIT BACKUP.BAT`:\n\n"
        "```bat\n"
        "@ECHO OFF\n"
        "CLS\n"
        "ECHO Backing up DOOM savegames to Drive A:...\n"
        "IF NOT EXIST A:\\NUL GOTO NO_DISK\n"
        "XCOPY C:\\DOOM\\DOOMSAV*.DSG A:\\SAVES\\ /I /Y\n"
        "ECHO Backup complete! Please remove your diskette.\n"
        "GOTO END\n"
        ":NO_DISK\n"
        "ECHO Error: Please insert a floppy disk into Drive A: and try again.\n"
        ":END\n"
        "```\n\n"
        "Save the file, and whenever you finish playing, simply type `BACKUP` at the DOS prompt!"
    ),
]

# Domain 2: PC Hardware & Upgrades
HARDWARE_PAIRS = [
    (
        "What does adding a 3dfx Voodoo 2 graphics accelerator do for a gaming PC, and how do I install it?",
        "The 3dfx Voodoo 2 is a dedicated 3D add-in card introduced in 1998. It does not handle 2D Windows desktop displays; instead, it works alongside your existing 2D graphics card (such as an S3 Trio64, Matrox Mystique, or ATI Rage Pro).\n\n"
        "**Installation Steps:**\n"
        "1. Insert the Voodoo 2 into an available PCI slot.\n"
        "2. Connect your 2D graphics card's VGA output to the Voodoo 2's 'VGA IN' port using the included short pass-through cable.\n"
        "3. Connect your CRT monitor directly to the Voodoo 2's 'VGA OUT' port.\n\n"
        "When you launch a 3D game using the 3dfx Glide API (such as Unreal, Quake II, or Tomb Raider), an internal mechanical relay clicks, taking over the video signal to render hardware-accelerated bilinear-filtered 3D graphics at 800x600 resolution. You can even pair two Voodoo 2 cards in SLI (Scan-Line Interleave) mode for 1024x768 resolution!"
    ),
    (
        "How do I set the jumpers on my IDE hard drive and CD-ROM drive when sharing a single ribbon cable?",
        "Parallel ATA (IDE) ribbon cables support up to two devices per channel using Master and Slave jumpers on the back of each drive.\n\n"
        "**Rules for configuration:**\n"
        "1. **Primary Device (Hard Drive):** Set the plastic jumper block on the pins labeled **MA** (Master). Connect this drive to the black connector at the far end of the 40-conductor ribbon cable.\n"
        "2. **Secondary Device (CD-ROM):** Set the jumper block on the pins labeled **SL** (Slave). Connect this drive to the gray middle connector.\n"
        "3. **Cable Orientation:** Ensure the red stripe along the edge of the IDE ribbon cable aligns with **Pin 1** on both the motherboard header and the back of the drives (Pin 1 is almost always adjacent to the 4-pin Molex power connector).\n\n"
        "Alternatively, if both drives support Cable Select, you can jumper both to **CS**, and the position on the cable will determine Master/Slave hierarchy."
    ),
    (
        "What is the difference between Socket 7 and Slot 1 motherboards?",
        "Socket 7 and Slot 1 represent the major motherboard interface transition of the late 1990s:\n\n"
        "- **Socket 7:** A 321-pin zero-insertion-force (ZIF) socket introduced for the original Intel Pentium and Pentium MMX. AMD expanded this into 'Super Socket 7' (supporting 100 MHz Front Side Bus) for the K6-2 and K6-III processors. The Level 2 cache chip was mounted on the motherboard itself.\n"
        "- **Slot 1 (Single Edge Contact Cartridge - SECC):** A 242-lead edge connector developed by Intel for the Pentium II and early Pentium III. Because motherboard cache speeds were becoming a bottleneck, Intel placed the CPU die and high-speed L2 cache chips onto a small daughterboard encased inside a large black cartridge that plugged vertically into Slot 1."
    ),
    (
        "Why is my Sound Blaster 16 making a buzzing loop or no sound in DOS games?",
        "Sound Blaster 16 issues in pure DOS are almost universally caused by mismatched hardware jumper settings, IRQ conflicts, or an incorrect `BLASTER` environment variable.\n\n"
        "1. **Check IRQ Conflicts:** Standard SB16 settings use IRQ 5. If your motherboard has a network card or parallel port using IRQ 5 or IRQ 7, sound playback will hang.\n"
        "2. **Verify BLASTER String:** At the DOS prompt, type `SET` and check for:\n"
        "   `SET BLASTER=A220 I5 D1 H5 P330 T6`\n"
        "3. **Run DIAGNOSE.EXE:** Run Creative's `C:\\SB16\\DIAGNOSE.EXE` to test 8-bit voice, 16-bit voice, and FM synthesis. If the digital 8-bit test passes but the 16-bit test locks up, your high DMA channel (H5) is conflicting with an IDE controller or SCSI card."
    ),
]

# Domain 3: Classic Gaming Lore & Secrets
GAMING_PAIRS = [
    (
        "How do I find all 120 Power Stars and reach Yoshi on the castle roof in Super Mario 64?",
        "To find Yoshi on the roof of Peach's Castle in Super Mario 64, you must collect all 120 Power Stars across the 15 main courses, the castle secret stars, and the Bowser stages.\n\n"
        "**Key Secret Stars to remember:**\n"
        "- The Princess's Secret Slide (two stars: finishing and finishing under 20.9 seconds).\n"
        "- The Secret Aquarium inside the wall of Jolly Roger Bay's room.\n"
        "- Catching Mips the Rabbit in the basement twice (at 15 and 50 stars).\n"
        "- Talking to the Toad attendants in various castle hallways.\n\n"
        "Once you defeat Bowser in the Sky with 120 stars, watch the ending credits, then return outside the castle. The cannon grate near the moat lake will be open! Fire Mario onto the roof to meet Yoshi. Yoshi will speak to you, award Mario 100 extra lives, and give him an enhanced triple jump that sparkles with stars!"
    ),
    (
        "What is the best way to navigate the Water Temple in The Legend of Zelda: Ocarina of Time without getting lost?",
        "The Water Temple in Ocarina of Time is notorious because it requires raising and lowering the water level across three distinct heights.\n\n"
        "**Key tips for smooth navigation:**\n"
        "1. **Equip the Iron Boots frequently:** Assign the Iron Boots and Hookshot to your C-buttons so you can toggle them swiftly.\n"
        "2. **The Central Pillar Secret:** The most easily missed Small Key is inside the central pillar. When you raise the water to the second level inside the pillar, a floating wooden platform rises, exposing a hidden submerged passage underneath! Sink to the bottom with your Iron Boots to claim the key.\n"
        "3. **Defeating Dark Link:** In the illusory room with the lonely tree, you will face Dark Link. Using your Master Sword can be difficult because he mirrors your slashes. Instead, use Din's Fire, the Megaton Hammer, or the Biggoron's Sword to bypass his guard easily!\n"
        "4. **Longshot Upgrade:** Defeating Dark Link grants you the Longshot, doubling your Hookshot reach and unlocking the highest chambers."
    ),
    (
        "How do I unlock the invincibility cheat in Facility on GoldenEye 007?",
        "Unlocking Invincibility in GoldenEye 007 is one of the most famous challenges on the Nintendo 64. You must complete the **Facility** level on **00 Agent** difficulty in under **2 minutes and 5 seconds (2:05)**.\n\n"
        "**Speedrun strategy:**\n"
        "1. **Strafing Speed:** Use control style 1.2 or strafe using C-Left/C-Right while running forward to move at maximum diagonal velocity.\n"
        "2. **Bypass Guards:** Do not stop to shoot guards unless necessary. Run straight through the ventilation shaft, shoot the console to open the security doors, and sprint into the laboratory corridors.\n"
        "3. **Dr. Doak RNG:** Dr. Doak's spawn location is random. If he does not appear in the first hallway lab to give you the door decoder card, restart the mission immediately.\n"
        "4. **Bottling Room:** Throw remote mines onto the gas tanks while running toward the exit conveyor belt, detonate them, and hit the door switch before the timer reaches 2:05!"
    ),
    (
        "What are the classic cheat codes for the original PC version of Doom (1993)?",
        "In the original MS-DOS version of Doom, cheat codes can be typed directly on your keyboard at any time during gameplay:\n\n"
        "- `IDDQD`: Degreelessness Mode (God mode - full invulnerability).\n"
        "- `IDKFA`: Very Happy Ammo (All weapons, maximum ammunition, 200% armor, and all blue, yellow, and red keycards/skulls).\n"
        "- `IDFA`: Happy Ammo (All weapons and ammo, but without granting keys).\n"
        "- `IDCLIP` / `IDSPISPOPD`: No-clipping mode (allows walking through walls and solid obstacles).\n"
        "- `IDCLEVxy`: Level warp (e.g., `IDCLEV13` warps to Episode 1, Mission 3).\n"
        "- `IDCHOPPERS`: Grants the chainsaw with a fun humorous message.\n"
        "- `IDDT`: Toggles full map details on the automap (press once for full architecture, twice for all monsters and items)."
    ),
]

# Domain 4: Dial-Up & 90s Internet Culture
INTERNET_PAIRS = [
    (
        "What do the modem screech and tones mean when connecting to the internet over a 56k modem?",
        "The distinctive sound produced by a dial-up modem during connection is the **V.90 / V.34 handshake**, where two modems negotiate communication speeds across analog copper telephone lines.\n\n"
        "**The sequence breaks down as follows:**\n"
        "1. **Dial Tone & DTMF Tones:** The modem opens the phone line (`ATH1`) and dials your ISP's telephone number (`ATDT 555-1234`).\n"
        "2. **Answer Tone:** The remote ISP modem answers with a high-pitched 2100 Hz tone, disabling echo suppressors on the telephone network.\n"
        "3. **Probing Tones (Dual Buzzing):** Both modems send frequency sweeps across the audio spectrum (300 Hz to 3400 Hz) to test line noise, signal attenuation, and high-frequency loss.\n"
        "4. **Modulation Scramble (Hissing White Noise):** The modems train their adaptive equalizers and settle on the highest stable speed (e.g., 28.8k, 33.6k, or 56k baud).\n"
        "5. **Silence:** Once synchronized, the modem speaker is muted (`ATM0`), and PPP connection handshakes begin in Windows Dial-Up Networking!"
    ),
    (
        "How do I join an IRC channel and what are the essential commands?",
        "Internet Relay Chat (IRC) is one of the most popular real-time chat networks of the 1990s (hosted on EFnet, IRCnet, and Undernet). Using a client like mIRC for Windows:\n\n"
        "1. **Connect to a server:** `/server irc.undernet.org`\n"
        "2. **Set your nickname:** `/nick RetroGamer99`\n"
        "3. **Join a channel:** `/join #retrogaming` (channels always begin with `#`)\n"
        "4. **List channels:** `/list` (or `/list *nintendo*` to find specific topics)\n"
        "5. **Send a private message:** `/msg CoolDude hello there!`\n"
        "6. **Perform an action:** `/me grabs a slice of pizza`\n"
        "7. **Leave a channel:** `/part #retrogaming` or `/quit Goodbye everyone!`"
    ),
    (
        "How do I build a simple webpage with HTML 3.2 including a table and background color?",
        "In the late 1990s, HTML 3.2 and 4.0 relied heavily on tables for layout. You can create a classic homepage in Notepad and save it as `INDEX.HTM`:\n\n"
        "```html\n"
        "<!DOCTYPE HTML PUBLIC \"-//W3C//DTD HTML 3.2//EN\">\n"
        "<HTML>\n"
        "<HEAD><TITLE>Welcome to My 90s Homepage!</TITLE></HEAD>\n"
        "<BODY BGCOLOR=\"#000080\" TEXT=\"#FFFFFF\" LINK=\"#FFFF00\" VLINK=\"#00FF00\">\n"
        "<CENTER>\n"
        "<H1><FONT COLOR=\"#FFCC00\">My Retro Corner</FONT></H1>\n"
        "<HR WIDTH=\"80%\">\n"
        "<TABLE BORDER=\"1\" CELLPADDING=\"10\" CELLSPACING=\"0\" BGCOLOR=\"#000000\" WIDTH=\"500\">\n"
        "  <TR>\n"
        "    <TH COLSPAN=\"2\">Navigation & Links</TH>\n"
        "  </TR>\n"
        "  <TR>\n"
        "    <TD WIDTH=\"50%\"><A HREF=\"games.htm\">Classic Games</A></TD>\n"
        "    <TD WIDTH=\"50%\"><A HREF=\"hardware.htm\">PC Hardware Rig</A></TD>\n"
        "  </TR>\n"
        "</TABLE>\n"
        "<P><I>Best viewed in Netscape Navigator 4.0 at 800x600 resolution!</I></P>\n"
        "</CENTER>\n"
        "</BODY>\n"
        "</HTML>\n"
        "```"
    ),
]

# Domain 5: Encarta-Style Encyclopedia Facts
ENCARTA_PAIRS = [
    (
        "Can you describe the planets of the solar system in order from the sun?",
        "The solar system consists of nine recognized planets orbiting our central G-type star, the Sun (classified according to 1990s astronomy standards):\n\n"
        "1. **Mercury:** The smallest terrestrial planet, heavily cratered with extreme temperature variations ranging from 430°C on the sunny side to -180°C on the dark side.\n"
        "2. **Venus:** Often called Earth's sister planet in size, enveloped in a dense carbon dioxide atmosphere with sulfuric acid clouds producing an intense runaway greenhouse effect.\n"
        "3. **Earth:** The third planet, uniquely possessing vast liquid water oceans, an oxygen-rich atmosphere, and teeming life.\n"
        "4. **Mars:** The Red Planet, distinguished by iron oxide dust, the towering volcano Olympus Mons, and massive ancient dry riverbeds.\n"
        "5. **Jupiter:** The largest planet in the solar system, a gas giant boasting the Great Red Spot storm and four prominent Galilean moons (Io, Europa, Ganymede, Callisto).\n"
        "6. **Saturn:** Renowned for its magnificent, broad ring system composed of billions of ice particles and rock fragments.\n"
        "7. **Uranus:** An ice giant with a pale cyan hue due to atmospheric methane, featuring a unique rotational axis tilted nearly 98 degrees on its side.\n"
        "8. **Neptune:** A deep blue ice giant known for fierce supersonic winds and the Great Dark Spot observed by Voyager 2.\n"
        "9. **Pluto:** A small, distant world composed of rock and nitrogen ice, accompanied by its relatively large moon Charon in a highly elliptical orbit."
    ),
    (
        "Who was Charles Babbage and what was the Difference Engine?",
        "Charles Babbage (1791–1871) was an English mathematician, philosopher, and mechanical engineer widely recognized as the 'Father of Computing'.\n\n"
        "In the early 19th century, mathematical, navigational, and astronomical tables were calculated by human clerks called 'computers', frequently leading to disastrous errors. In 1822, Babbage designed the **Difference Engine**, a massive mechanical calculator designed to tabulate polynomial functions automatically using the mathematical method of finite differences.\n\n"
        "Although engineering limitations prevented Babbage from finishing the full machine during his lifetime, he subsequently conceptualized the **Analytical Engine**. This visionary design introduced the core architecture of modern digital computers: a 'Store' (memory), a 'Mill' (arithmetic processing unit), and sequential control via punched cards, famously programmed by mathematician Ada Lovelace."
    ),
    (
        "How did the Apollo Moon missions navigate across space using the Apollo Guidance Computer?",
        "The Apollo Guidance Computer (AGC), developed by the MIT Instrumentation Laboratory in the 1960s, was one of the earliest operational computers to use silicon integrated circuits.\n\n"
        "Weighing 70 pounds and consuming only 55 watts, the AGC possessed approximately 2,048 words of 16-bit magnetic-core RAM and 36,864 words of read-only 'core rope memory', woven by hand into textile-like looms.\n\n"
        "Astronauts interacted with the computer using the **DSKY (Display and Keyboard)** interface through two-digit numeric codes called **Verbs** and **Nouns**. For example, entering `Verb 37 Enter 06 Enter` instructed the computer to run program P06 (Standby). The AGC's robust real-time operating system prioritized critical flight maneuvers, famously recovering from radar overload alarms (Program Alarm 1202) during Apollo 11's lunar touchdown."
    ),
]

ALL_CATEGORIES = [
    ("vintage_os", OS_AND_SOFTWARE_PAIRS),
    ("pc_hardware", HARDWARE_PAIRS),
    ("classic_gaming", GAMING_PAIRS),
    ("dialup_culture", INTERNET_PAIRS),
    ("encarta_facts", ENCARTA_PAIRS),
]


def generate_variations(q: str, a: str) -> List[Tuple[str, str]]:
    """Generate subtle natural conversational variations of a Q&A pair."""
    prefixes = [
        "",
        "Hello! ",
        "Hi assistant, ",
        "Quick question: ",
        "Can you help me? ",
    ]
    suffixes = [
        "",
        " Thanks!",
        " Thank you in advance.",
        " Any advice?",
    ]
    
    variations = []
    for _ in range(4):
        p = random.choice(prefixes)
        s = random.choice(suffixes)
        q_mod = f"{p}{q}{s}".strip()
        variations.append((q_mod, a))
    return variations


def sample_retro_pairs(target_count: int = 10000) -> Iterator[Tuple[str, str, str]]:
    """Yield (domain, question, answer) tuples for the synthetic corpus."""
    pool = []
    for domain, pairs in ALL_CATEGORIES:
        for q, a in pairs:
            pool.append((domain, q, a))
            for q_var, a_var in generate_variations(q, a):
                pool.append((domain, q_var, a_var))

    random.seed(1996)  # Deterministic seed for reproducible generation
    for i in range(target_count):
        domain, q, a = random.choice(pool)
        yield domain, q, a


def export_dataset(out_path: Path, target_count: int = 10000, fmt: str = "jsonl"):
    """Export dataset to JSONL or text file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Generating {target_count:,} retro assistant examples into {out_path} (format={fmt})...")

    if fmt == "jsonl":
        with open(out_path, "w", encoding="utf-8") as f:
            for idx, (domain, q, a) in enumerate(sample_retro_pairs(target_count)):
                doc = {
                    "id": f"retro_qa_{idx:06d}",
                    "domain": domain,
                    "instruction": q,
                    "output": a,
                    "text": f"User: {q}\nAssistant: {a}\n",
                }
                f.write(json.dumps(doc) + "\n")
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            for _, q, a in sample_retro_pairs(target_count):
                f.write(f"User: {q}\nAssistant: {a}\n\n")

    print(f"[+] Generation complete: {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Synthesize 1990s & early-2000s assistant training dataset.")
    parser.add_argument("--output", type=str, default="training_material/retro_assistant_dataset.jsonl",
                        help="Output path for synthesized dataset")
    parser.add_argument("--pairs", type=int, default=10000, help="Number of Q&A dialogue pairs")
    parser.add_argument("--format", type=str, choices=["jsonl", "text"], default="jsonl",
                        help="Output format (jsonl or text)")
    args = parser.parse_args()

    export_dataset(Path(args.output), args.pairs, args.format)


if __name__ == "__main__":
    main()
