"""Insert the fixed V6Y hot arena inside the SDK's zeroed BSS extent."""
from pathlib import Path

sdk = Path.home() / ".local/share/n64-toolchain/mips64-elf/lib/n64.ld"
text = sdk.read_text()
anchor = "    .bss : {"
if text.count(anchor) != 1:
    raise ValueError("unexpected SDK BSS layout")
text = text.replace(anchor, """    .v6vb_ram 0x8002dcc0 (NOLOAD) : {
        KEEP(*(.v6vb.activation))
        KEEP(*(.v6vb.weights))
    }
    ASSERT(SIZEOF(.v6vb_ram) == 0xec80, "V6VB activation/weight arena changed")
""" + anchor)
print(text, end="")
