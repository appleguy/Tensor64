"""PI reads of the wave queue without what does not belong to a band, and a last word from a build that stops.

A band ends inside a card sector, so its cartridge copy has padding (256 bytes for Q4 with 768
columns and for Q6). joint_wave_build.py --trim leaves the padding out of the queue's PI reads. The landing
keeps the full size, so every check of a packet's place holds as before.
"""
from mixed_direct_build import edit

LENGTH = {28672: 28416, 27136: 26880}


def native(data):
    cases = "".join(f"bytes=={a}u ? {b}u : " for a, b in LENGTH.items())
    data = edit(data, "    if (!vq_pi(ram,source,bytes,ready,vs.tail)) return false;\n",
                f"    if (!vq_pi(ram,source,{cases}bytes,ready,vs.tail)) return false;\n")
    return data


def last_word(data):
    """Why the guest stopped, in cartridge memory that outlives it (the console runner reads it)."""
    data = edit(data, "    /* Unknown custody: no reset, subsequent PIO, DMA, retry or USB terminal. */\n",
                """    const uint32_t word[8]={0x52540000u|reason,v8c_read(V8C_LIST),c->last_sd,c->last_pi,0,0,0,v8c_clock()};
    for (unsigned i=0;i<8;++i) v8c_write(0x1ffe1f00u+4*i,word[i]);
    /* Unknown custody: no reset, subsequent PIO, DMA, retry or USB terminal. */
""")
    # The card recorder of the cartridge image; its contents outlive a stop as well. Left on, it
    # writes into the memory that the next program's card start uses.
    data = edit(data, "    v8c_roll.settle=v8c_clock()-off;\n",
                "    v8c_roll.settle=v8c_clock()-off;\n    v8c_write(0x1fff0058u,0);\n")
    return edit(data, "    v8c_roll.setup=v8c_clock()-start;\n",
                "    v8c_roll.setup=v8c_clock()-start;\n    v8c_write(0x1fff0058u,0x00004f47u);\n")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
