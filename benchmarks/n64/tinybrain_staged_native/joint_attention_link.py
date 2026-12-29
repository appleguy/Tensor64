"""Compare linked attention arms using joint_state_link.image."""
import sys

if "image" not in globals():  # The streamed SDK check includes the ELF reader inline.
    from joint_state_link import image


def compare(serial, early):
    a, syms = image(serial, "tinybrain_joint_attention_serial")
    b, fast = image(early, "tinybrain_joint_attention_active")
    assert syms==fast and a.keys()==b.keys()
    selector,length=syms["jva_early"]
    assert length==4
    for name,(start,size,contents) in a.items():
        if contents is not None and start<=selector<start+size:
            i=selector-start
            assert 0<=i<=size-4 and contents[i:i+4]==bytes(4)
            contents=contents[:i]+b"\0\0\0\1"+contents[i+4:]
        if name==".rodata":
            contents=(contents.replace(b"TBJQ",b"TBJA").replace(b"tbjq29",b"tbja29")
                      .replace(b"tinybrain_joint_attention_serial",b"tinybrain_joint_attention_active"))
        assert (start,size,contents)==b[name],name
        print(name,f"{start:08x}",size)
    for name in ("buffer","hp_second","scratch","v8c_hp","v8c_ahead","__bss_end","jva_early"):
        addr,size=syms[name]
        print(name,f"[{addr:08x},{addr+size:08x})")
    print("All symbol placements and allocated sections match after the selector and tag/build normalization.")


if __name__=="__main__":
    compare(*sys.argv[1:])

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
