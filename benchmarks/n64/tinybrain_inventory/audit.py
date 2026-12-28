"""Read-only checks against the linked Mac ELF and ROM in their build location."""
from build import mac, SDK

CHECK = r'''
from pathlib import Path
import re
import subprocess
import sys

sdk=Path(sys.argv[1])
elf=Path("obj/tinybrain_inventory.elf")
rom=Path("tinybrain_inventory.z64").read_bytes()
tools=sdk/"bin"
def image(tool,*args):
    return subprocess.check_output([tools/("mips64-elf-"+tool),*args,elf],text=True)

nm=image("nm","-n")
listing=image("objdump","-d")
symbols={line.split()[-1] for line in nm.splitlines() if line.split()}
required={"__wrap_disk_"+entry for entry in ("initialize","status","read","write","ioctl")}
required|={"f_mount","f_opendir","f_readdir","f_open","f_close","ff_oem2uni",
           "ff_uni2oem","t64_status_idle","t64_status_update","usb_sendheartbeat"}
assert required<=symbols,required-symbols
forbidden={"disk_write","disk_read","disk_initialize","f_getfree","f_write","f_mkfs",
           "f_unlink","f_rename","debug_init_sdfs","debug_init_sdlog",
           "cart_card_wr_dram","cart_card_wr_cart","sc_card_wr_dram","sc_card_wr_cart"}
assert not symbols&forbidden,symbols&forbidden

def routine(name):
    return re.search(rf"^[0-9a-f]+ <{name}>:\n(.*?)(?=^[0-9a-f]+ <|\Z)",
                     listing,re.M|re.S)[1]

for name in ("__wrap_disk_write","__wrap_disk_ioctl"):
    body=routine(name)
    assert not re.search(r"\bjalr?\b",body),body
    print(body.strip())
print("fatfs_io_wrapped=1 media_write_symbols=0 getfree=0 sdfs_init=0")
print("lfn_conversion_linked=1 status_idle_linked=1 usb_heartbeat_linked=1")
cfg=(sdk/"mips64-elf/include/fatfs/ffconf.h").read_text()
for key in ("FF_USE_LFN","FF_LFN_UNICODE","FF_LFN_BUF","FF_CODE_PAGE","FF_FS_READONLY",
            "FF_FS_EXFAT","FF_MIN_SS","FF_MAX_SS","FF_LBA64"):
    match=re.search(rf"^#define\s+{key}\s+(\d+)",cfg,re.M)
    print(f"{key}={match[1]}")
assert b"T64STATUS1" in rom and b"T64INV,END," in rom and b"T64INV,BEGIN," in rom
assert rom[:4]==bytes.fromhex("80371240") and rom[8:12]==bytes.fromhex("80000400")
assert rom[0x3c:0x3e]!=b"ED"
assert rom[0x20:0x34].rstrip(b"\0 ")==b"T64 Inventory",rom[:64].hex()
print(f"rom_bytes={len(rom)} entry=0x80000400 title=T64 Inventory header={rom[:64].hex()}")
'''

if __name__ == "__main__":
    mac("python3", "-B", "-", SDK, content=CHECK)
