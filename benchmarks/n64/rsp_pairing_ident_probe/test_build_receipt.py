"""HOST synthetic ELF/ROM rejection tests; no runtime or capture evidence."""
import struct
import unittest
from unittest.mock import patch
import write_build_receipt as receipt


def synthetic_link(*, extra_symbol=None, address=0x80002000):
    """Minimal big-endian ELF32 with one real 4 KiB RSP data object."""
    image = bytes(range(256))*16
    text = bytes.fromhex("03e0000800000000")
    strings = b"\0p000_case\0" + ((extra_symbol+"\0").encode() if extra_symbol else b"")
    section_names = b"\0.text\0.rodata\0.strtab\0.symtab\0.shstrtab\0"
    symbols = bytes(16)+struct.pack(">IIIBBH",1,address,4096,0x11,0,2)
    if extra_symbol:
        symbols += struct.pack(">IIIBBH",11,0x80001000,8,0x12,0,1)
    raw = bytearray(bytes(52))
    sections = [(0,)*10]
    for name, data, kind, flags, base, link, size in (
        (".text",text,1,6,0x80001000,0,0),
        (".rodata",image,1,2,address,0,0),
        (".strtab",strings,3,0,0,0,0),
        (".symtab",symbols,2,0,0,3,16),
        (".shstrtab",section_names,3,0,0,0,0),
    ):
        sections.append((section_names.index(name.encode()+b"\0"),kind,flags,base,len(raw),len(data),link,0,8,size))
        raw.extend(data)
    offset = len(raw)
    for section in sections: raw.extend(struct.pack(">IIIIIIIIII",*section))
    ident = b"\x7fELF\x01\x02\x01"+bytes(9)
    struct.pack_into(">16sHHIIIIIHHHHHH",raw,0,ident,2,8,1,0x80001000,0,offset,0,52,0,0,40,len(sections),5)
    rom = bytes.fromhex("80371240")+text+image
    return bytes(raw),rom,{"p000_case":image}


class ReceiptTests(unittest.TestCase):
    def test_accepts_linked_image_and_allocated_sections(self):
        elf,rom,images = synthetic_link()
        linked,sections = receipt.check_link(elf,rom,{},images)
        self.assertEqual(linked["p000_case"]["sha256"],receipt.sha(images["p000_case"]))
        self.assertEqual(set(sections),{".text",".rodata"})

    def test_rejects_changed_linked_rsp_word(self):
        elf,rom,images = synthetic_link()
        images["p000_case"] = bytes(4096)
        with self.assertRaisesRegex(ValueError,"linked RSP image mismatch"):
            receipt.check_link(elf,rom,{},images)

    def test_rejects_rom_with_different_code(self):
        elf,rom,images = synthetic_link()
        rom = rom[:4]+bytes(8)+rom[12:]
        with self.assertRaisesRegex(ValueError,"section absent in ROM"):
            receipt.check_link(elf,rom,{},images)

    def test_rejects_wrong_rom_byte_order(self):
        elf,rom,images = synthetic_link()
        with self.assertRaisesRegex(ValueError,"byte-order"):
            receipt.check_link(elf,b"BAD!"+rom[4:],{},images)

    def test_rejects_misaligned_rsp_image(self):
        elf,rom,images = synthetic_link(address=0x80002004)
        with self.assertRaisesRegex(ValueError,"alignment"):
            receipt.check_link(elf,rom,{},images)

    def test_rejects_timing_restoring_and_cart_initialization_helpers(self):
        for symbol in ("sc64aux_prepare_recovery_io","sc64aux_reboot","sc64aux_init","cart_init","t64_crash_recovery_startup_gate"):
            with self.subTest(symbol=symbol):
                elf,rom,images = synthetic_link(extra_symbol=symbol)
                with self.assertRaisesRegex(ValueError,"forbidden linked helper"):
                    receipt.check_link(elf,rom,{},images)

    def test_rejects_changed_committed_prediction(self):
        original_git=receipt.git
        def changed_git(*args):
            value=original_git(*args)
            return value+b" " if args[0]=="show" and args[1].endswith("predictions.frozen.json") else value
        with patch.object(receipt,"git",side_effect=changed_git):
            with self.assertRaisesRegex(ValueError,"immutable freeze/input changed"):
                receipt.verify_freeze()

    def test_rejects_changed_model_source(self):
        with patch.object(receipt,"file_sha",return_value="0"*64):
            with self.assertRaisesRegex(ValueError,"model source differs from freeze"):
                receipt.verify_freeze()


if __name__ == "__main__": unittest.main()
