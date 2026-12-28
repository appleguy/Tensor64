    // Save the complete request. A synchronous reset can remove the
    // master's cycle between request and ACK while the RAM clock continues.
    // The pending bit is initialized at configuration, not cleared by that
    // reset. A completed request drains on the next clock in either case.
    logic ram_store = 1'b0;
    logic [8:0] store_index;
    logic [3:0] store_mask;
    logic [31:0] store_data;
    wire [31:0] ram_merged;
    wire [8:0] ram_read_index = ram_store ? (store_index ^ 9'd1) : ram_addr;
    for (genvar lane=0; lane<4; lane=lane+1) begin : merge_lane
        assign ram_merged[lane*8 +: 8] = store_mask[lane] ?
            store_data[lane*8 +: 8] : ram_output[lane*8 +: 8];
    end
    always_ff @(posedge clk) begin
        ram_store <= dbus_cycle && !dbus_ack && dbus_write && dbus_addr[31:30] == 2'b10;
        store_index <= dbus_addr[10:2];
        store_mask <= dbus_wmask;
        store_data <= dbus_wdata;
        ram_output <= ram[ram_read_index];
        // A one-clock reset may restart the instruction bus during drain.
        // Acknowledge only after the normal address has reached the RAM.
        ibus_ack <= ibus_cycle && !ibus_ack && !ram_store;
    end
    always_ff @(posedge clk) begin
        if (ram_store) ram[store_index] <= ram_merged;
    end
