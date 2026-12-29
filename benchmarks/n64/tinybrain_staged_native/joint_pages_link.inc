"""Consume after the image reader from joint_state_link.py."""

def pages_pair(control, early):
    old, a = image(control, "tinybrain_joint_pages_control")
    new, b = image(early, "tinybrain_joint_pages_overlap")
    assert a==b
    assert old.keys()==new.keys()
    selector = a["jvp_early"][0]
    for name,(addr,size,data) in old.items():
        next_addr,next_size,next_data = new[name]
        assert (addr,size)==(next_addr,next_size), name
        if name==".rodata" or name==".data":
            data = data.replace(b"TBJW",b"TBJY").replace(b"tbjw29",b"tbjy29")
            data = data.replace(b"tinybrain_joint_pages_control",b"tinybrain_joint_pages_overlap")
        if addr<=selector<addr+size:
            i=selector-addr
            assert data[i:i+4]==b"\0\0\0\0" and next_data[i:i+4]==b"\0\0\0\1"
            data=data[:i]+next_data[i:i+4]+data[i+4:]
        assert data==next_data, name
    print("all allocated symbols and instructions match after capture strings and selector normalization")
    for key in ("jvp_early","buffer","hp_second","scratch","projection_input","strip_raw",
                "v8c_pages","v8c_ahead","v8c_hp","jv","jv_counts","__bss_end"):
        if key in a:
            addr, size = a[key]
            print(f"{key} [{addr:08x},{addr+size:08x}) {size}")


if __name__=="__main__":
    pages_pair(*sys.argv[1:])

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
