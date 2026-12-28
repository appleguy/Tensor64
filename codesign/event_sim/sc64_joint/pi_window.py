"""Move the four-way PI flash reservation reduction after the window registers."""


def window_edits():
    start="    logic [31:0] mem_offset;"
    arm="                    n64_scb.pi_flash_active <= 1'b1;"
    anchors=("1000_0000) + BOOTLOADER_OFFSET;","13FE_0000) + SHADOW_OFFSET;",
             "1400_0000) + FLASH_OFFSET;","1FFC_0000) + SHADOW_OFFSET;")
    pairs=[(start,start+"""
    // Each window latches on the original ALE_H decode edge. This keeps
    // the external request visible to the arbiter in the same cycle.
    (* keep *) logic [3:0] flash_window;
    assign n64_scb.pi_flash_active = |flash_window;"""),
           ("n64_scb.pi_flash_active <= 1'b0;","flash_window <= 4'd0;")]
    for i,addr in enumerate(anchors):
        original=addr+"\n"+arm
        pairs.append((original,original.replace("n64_scb.pi_flash_active",f"flash_window[{i}]")))
    return pairs
