"""Offline queue sensitivity. Apply after row_study in Verilator's input filter."""


def instrument(name, data, change):
    if name not in ("n64_pi.sv", "sd_top.sv"):
        return data
    text = data.decode().replace("\r\n", "\n")
    if name == "sd_top.sv":
        # Keep the same 16-byte address granularity. Do not change cancellation
        # or release ordering. The collector still drains in whole groups.
        start = text.index("module sd_collect")
        head, block = text[:start], text[start:]
        for old, new in (
            ("words [0:15]", "words [0:63]"),
            ("[4:0] wptr, rptr", "[6:0] wptr, rptr"),
            ("[4:0] fill = wptr - rptr;", """[6:0] fill = wptr - rptr;
    bit deep;
    initial deep = $test$plusargs("DEEP");
    wire space = fill < (deep ? 7'd64 : 7'd16);"""),
            ("fill[4] || (!group32 && fill[3])", "fill >= (group32 ? 7'd16 : 7'd8)"),
            ("words[wptr[3:0]]", "words[wptr[5:0]]"),
            ("words[rptr[3:0]]", "words[rptr[5:0]]"),
        ):
            block = change(block, old, new)
        if block.count("!fill[4]") != 2:
            raise ValueError("unexpected collector handshake")
        return (head + block.replace("!fill[4]", "space")).encode()

    # Model a 32-word PI queue. RESERVE reads ahead eight additional halfwords
    # during sharing and requires that same extra reserve before SD admission.
    # SOON separately tests a one-word reduction in the installed grant guard.
    for var in ("fast_wptr", "fast_rptr", "fast_rgray", "fast_rnext", "fast_rgray_ff",
                "fast_rptr_sync", "fast_fill"):
        delimiter = " " if var in ("fast_rnext", "fast_rgray_ff") else ";"
        text = change(text, "[4:0] " + var + delimiter, "[5:0] " + var + delimiter)
    for old, new in (
        ("fast_mem [0:15]", "fast_mem [0:31]"),
        ("fast_mem[fast_rnext[3:0]]", "fast_mem[fast_rnext[4:0]]"),
        ("fast_mem[fast_wptr[3:0]]", "fast_mem[fast_wptr[4:0]]"),
        ("fast_rptr_sync[4] = fast_rgray_ff[1][4];", "fast_rptr_sync[5] = fast_rgray_ff[1][5];"),
        ("int i = 3; i >= 0; i--) fast_rptr_sync", "int i = 4; i >= 0; i--) fast_rptr_sync"),
        ("    wire fast_mem_write =", """    bit reserve, soon;
    initial begin
        reserve = $test$plusargs("RESERVE");
        soon = $test$plusargs("SOON");
    end
    wire fast_mem_write ="""),
        ("(share && fast_fill == 5'd11)", "(share && fast_fill < (reserve ? 6'd20 : 6'd12))"),
        ("(fast_fill >= 5'd12)", "(fast_fill >= (reserve ? 6'd20 : soon ? 6'd11 : 6'd12))"),
    ):
        text = change(text, old, new)
    return text.encode()
