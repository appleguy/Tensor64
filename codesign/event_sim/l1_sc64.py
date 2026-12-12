"""Physical SC64 transport layout for a verified R1 V3 capsule.

The 2 MiB in the native index is a space allowance. USB writes into the
cartridge, so copying a payload contiguously after a 2 MiB executable is
unsafe. Reserve a real hole and account for the save window independently.
All addresses here are file offsets unless a bus base is added explicitly.
"""
from dataclasses import dataclass

BASE = 0x10000000
PROGRAM = 0x140000
USB = 0x3800000
RESUME = 0x3900000
SAVE = 0x3FE0000
LIMIT = 0x4000000
SPLIT_TENSOR = "core.4.up"
SPLIT_EXPERT = 5  # zero based
STRIPE = 8256
MATRIX = 16 * STRIPE
BANK = 12 * STRIPE


@dataclass(frozen=True)
class Media:
    pivot: int
    length: int

    def __post_init__(self):
        if (type(self.pivot) is not int or type(self.length) is not int or
                not 0 < self.pivot < self.length or self.pivot % 16 or self.length % 8 or
                PROGRAM + self.pivot > USB or self.padded > SAVE):
            raise ValueError("SC64 extent cannot fit between program, USB and save")

    @property
    def end(self):
        return RESUME + self.length - self.pivot

    @property
    def padded(self):
        return (self.end + 0x3fff) & ~0x3fff

    def offset(self, source, size):
        if (type(source) is not int or type(size) is not int or source < 0 or size <= 0 or
                (source | size) & 7 or source + size > self.length):
            raise ValueError("invalid capsule request")
        if source >= self.pivot:
            return RESUME + source - self.pivot
        if source + size > self.pivot:
            raise ValueError("PI request would cross USB")
        return PROGRAM + source

    def describe(self):
        return dict(schema="t64.sc64.dual.v1", base=BASE, size=self.padded, pivot=self.pivot,
                    logical_bytes=self.length, executable=[0,PROGRAM],
                    segments=[[PROGRAM,PROGRAM+self.pivot],[RESUME,self.end]],
                    logger=[USB,RESUME], save=[SAVE,LIMIT],
                    pre_log_unused=USB-PROGRAM-self.pivot, tail_free=SAVE-self.end,
                    padded_tail_free=SAVE-self.padded)

    def package(self, program, payload):
        if (len(program)>PROGRAM or len(program)<0x1000 or
                program[:4] != b"\x80\x37\x12\x40" or len(payload)!=self.length):
            raise ValueError("expected a big endian N64 image and matching capsule")
        rom=bytearray(self.padded)
        rom[:len(program)] = program
        rom[PROGRAM:PROGRAM+self.pivot] = payload[:self.pivot]
        rom[RESUME:self.end] = payload[self.pivot:]
        return bytes(rom)

    def extract(self, rom):
        if len(rom)!=self.padded:
            raise ValueError("wrong physical image length")
        return rom[PROGRAM:PROGRAM+self.pivot]+rom[RESUME:self.end]


def layout(boot):
    if (boot["schema"]!="t64.boot.f128.1" or boot["profile"]!="e3fix" or
            boot["native"]!="r1-luv-v3" or not boot["correction"]):
        raise ValueError("requires V3 F128 boot layout with C13")
    g=boot["tensors"][SPLIT_TENSOR]
    if g["target"]!="routed" or g["size"]!=29*MATRIX:
        raise ValueError("unexpected up projection")
    media=Media(g["cart"]+SPLIT_EXPERT*MATRIX,boot["memory"]["model_rom"])
    if media.pivot!=57397760 or media.length!=64569288:
        raise ValueError("unreviewed V3 transport revision")
    for s,_,n in boot["transfers"]:
        media.offset(s,n)
    for entry in boot["tensors"].values():
        if entry["target"]=="routed":
            if entry["size"]!=29*MATRIX:
                raise ValueError("unexpected routed tensor")
            for i in range(29):
                media.offset(entry["cart"]+i*MATRIX,MATRIX)
        else:
            media.offset(entry["cart"],entry["size"])
    return media
