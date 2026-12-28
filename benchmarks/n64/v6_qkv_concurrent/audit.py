"""Verify linked ROM, stock prefix, driver entry, and CPU Count spacing."""
import subprocess
import sys

from emit import MAC_PIN, NAME, layer, once, pinned_layer


def script():
    source=pinned_layer("audit.py")
    old=sys.modules["emit"]
    scope={"__name__":"layer_audit"}
    try:
        sys.modules["emit"]=layer
        exec(source,scope)
        code=scope["audit_script"]()
    finally:
        sys.modules["emit"]=old
    code=once(code,'NAME = "v6_qkv_layer"',f'NAME = "{NAME}"')
    code=once(code,'    assert Path("obj/q4.bin").read_bytes()==Path("../v6-k3-color-20261228/obj/q4.bin").read_bytes()',
              '''    ucode=Path("obj/q4.bin").read_bytes()
    donor=Path("../v6-qkv-layer-20261228/obj/q4.bin").read_bytes()
    assert len(donor)==512 and ucode.startswith(donor) and len(ucode)<=4096
    assert ucode in elf.read_bytes()
    assert carrier==Path("../v6-qkv-layer-20261228/obj/carrier.bin").read_bytes()
    rsp=subprocess.check_output([SDK/"mips64-elf-nm","-n","obj/q4.elf"],text=True)
    assert re.search(r"^a4001200 T raw_entry$",rsp,re.M)
    assert re.search(rf"^{0xa4001000+len(ucode):x} T _text_end$",rsp,re.M)
    print(f"stock_prefix={len(donor)} worker_entry=0x200 imem_bytes={len(ucode)} matched_layer_carrier=1")''')
    code=once(code,"stock_q4_equal=1","stock_q4_prefix_equal=1")
    code=once(code,'"append_rounded.constprop.0","next_output","output_progress","run_o")',
              '"append_rounded.constprop.0","next_output","output_progress","run_o",\n'
              '         "start_raw","finish_raw","concurrent_train")')
    return code


if __name__=="__main__":
    subprocess.run(["fleet-ssh","-C",f"/Volumes/NVM/T64-build/{MAC_PIN}","mac.local","python3 -B -"],
                   input=script(),text=True,check=True)
