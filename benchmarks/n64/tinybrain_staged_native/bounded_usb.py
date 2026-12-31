"""Keep console text inside the first 64 KiB of the cartridge's USB window.

The SDK stages each message at a fixed cartridge address and starts the next one
there again, so the window only has to hold the longest message. The linker sends
every usb_write call through a wrapper that splits longer ones. Nothing in the
guest asks the cartridge for USB input, so no host packet is written to SDRAM.
"""
import re

from joint_placement_v8 import USB_FLANKS

CAP = USB_FLANKS[0][1]-USB_FLANKS[0][0]
WRAPPER = f"""
extern void __real_usb_write(int type, const void *data, int size);
void __wrap_usb_write(int type, const void *data, int size)
{{
    const unsigned char *next=data;
    while (size>{CAP}) {{ __real_usb_write(type,next,{CAP}); next+={CAP}; size-={CAP}; }}
    __real_usb_write(type,next,size);
}}
"""


def preflight(remote, sdk):
    pass


def apply(unit, data):
    if unit.name != "native.c":
        return data
    return "#define T64_PACKED_FRONT_USB_BOUND 1\n"+data+WRAPPER


def link(cmd, sdk, name):
    old = "LDFLAGS += --wrap=v8x_execute"
    if sum(part.count(old) for part in cmd) != 1:
        raise ValueError("the link rule moved")
    return tuple(part.replace(old, old+" --wrap=usb_write") for part in cmd)


def verify(nm):
    names = set(re.findall(r" [Tt] (\S+)$", nm, re.M))
    if "__wrap_usb_write" not in names or names & {"usb_poll", "usb_read", "usb_purge"}:
        raise ValueError("the bounded USB writer is not linked, or USB input is")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
