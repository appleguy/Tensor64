"""Audit the linked guest or run the limited Ares ROM-PI control."""
import subprocess
import sys
from build import HERE, PIN, ROM, SDK

AUDIT = r'''
from pathlib import Path
import re
import subprocess
import sys

sdk=Path(sys.argv[1])
elf=Path("obj/tinybrain_stage.elf")
rom=Path("tinybrain_stage.z64").read_bytes()
def linked(tool,*options):
    return subprocess.check_output([sdk/"bin"/("mips64-elf-"+tool),*options,elf],text=True)

nm=linked("nm","-n")
listing=linked("objdump","-dz")
symbols={line.split()[-1] for line in nm.splitlines() if line.split()}
required={"__wrap_disk_"+entry for entry in ("initialize","status","read","write","ioctl")}
required|={"f_mount","f_lseek","cart_card_rd_dram","sc_card_rd_dram","t64_status_idle"}
assert required<=symbols,required-symbols
forbidden={"f_getfree","f_write","f_mkfs","debug_init_sdfs","debug_init_sdlog",
           "cart_card_wr_dram","cart_card_wr_cart","sc_card_wr_dram","sc_card_wr_cart",
           "sc_card_rd_cart","disk_write","cart_exit"}
assert not symbols&forbidden,symbols&forbidden

def routine(name):
    return re.search(rf"^[0-9a-f]+ <{name}>:[^\n]*\n(.*?)(?=^[0-9a-f]+ <|\Z)",
                     listing,re.M|re.S)[1]

for name in ("__wrap_disk_write","__wrap_disk_ioctl"):
    assert not re.search(r"\bjalr?\b",routine(name))
stock=routine("sc_card_rd_dram")
assert re.search(r"\b(?:sltiu|slti)\s+\w+,\w+,17\b",stock) or re.search(r"\bli\s+\w+,16\b",stock)
assert "data_cache_hit_writeback_invalidate" in stock and "dma_wait" in stock
for name in ("cart_card_rd_dram","sc_card_rd_dram","staged","main"):
    print(next(line for line in nm.splitlines() if line.endswith(" "+name)))

for name in ("staged","main"):
    instructions=[m.groups() for line in routine(name).splitlines()
                  if (m:=re.match(r"\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+(.*)",line))]
    reads=[i for i,(word,op) in enumerate(instructions) if "mfc0" in op and "c0_count" in op]
    for i in reads:
        assert all(word=="00000000" for word,op in instructions[i+1:i+5]),(name,i)
    assert reads,name
    print(f"{name}_hardened_count_reads={len(reads)}")
assert any("T64STATUS1" in s for s in rom.decode("latin1").split("\0"))
assert b"T64STG,STAGE," in rom and rom[8:12]==bytes.fromhex("80000400")
assert rom[0x3c:0x3e]!=b"ED" and rom[0x20:0x34].rstrip(b"\0 ")==b"T64 SD Stage"
print(f"rom_bytes={len(rom)} stock_16_sector_loop=1 write_denial=1 save_header=0")
'''

ARES=r'''
import os
from pathlib import Path
import selectors
import subprocess
import time

cfg=Path("tinybrain_stage_ares.bml")
cfg.write_text("""Video
  Driver: Metal
  Blocking: false
  ThreadedRenderer: true
Audio
  Driver: None
Input
  Defocus: Block
Nintendo64
  ExpansionPak: true
  Quality: SD
""")
command=["/Applications/ares.app/Contents/MacOS/ares","--system","Nintendo 64",
         "--no-file-prompt","--settings-file",str(cfg),"tinybrain_stage.z64"]
done=b"T64STG,END,mode=fallback,cases=0,errors=0,unmount=0,release=2,denied=0,restored=1"
with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as p:
    log=b""
    try:
        end=time.monotonic()+60
        with selectors.DefaultSelector() as select:
            select.register(p.stdout,selectors.EVENT_READ)
            while time.monotonic()<end:
                if not select.select(1):
                    continue
                data=os.read(p.stdout.fileno(),65536)
                if not data:
                    break
                os.write(1,data)
                log=(log+data)[-4096:]
                if b"T64STG,END," in log and b"\n" in log.split(b"T64STG,END,")[-1]:
                    break
    finally:
        if p.poll() is None:
            p.terminate()
        p.wait(timeout=5)
    assert b"T64STG,FALLBACK,n=3,bad=0,guard=0,ok=1" in log and done in log
'''

if __name__=="__main__":
    subprocess.run(["fleet-ssh","-C",PIN,"mac.local","python3","-B","-",SDK],
                   input={"audit":AUDIT,"ares":ARES}[sys.argv[1]],text=True,check=True)
