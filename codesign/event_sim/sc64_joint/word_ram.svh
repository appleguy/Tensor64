    // The core holds a data request through its registered ACK. Read the
    // old word on request, then merge enabled bytes into a full-width store
    // on ACK. Instruction and data transactions do not overlap. Keep the
    // read output stable on a store to avoid same-address RAM collision.
    wire ram_store = dbus_ack && dbus_cycle && dbus_write && dbus_addr[31:30] == 2'b10;
    wire [31:0] ram_merged;
    for (genvar lane=0; lane<4; lane=lane+1) begin : merge_lane
        assign ram_merged[lane*8 +: 8] = dbus_wmask[lane] ?
            dbus_wdata[lane*8 +: 8] : ram_output[lane*8 +: 8];
    end
    always_ff @(posedge clk) begin
        if (!ram_store) ram_output <= ram[ram_addr];
        ibus_ack <= ibus_cycle && !ibus_ack;
    end
    always_ff @(posedge clk) begin
        if (ram_store) ram[dbus_addr[10:2]] <= ram_merged;
    end
