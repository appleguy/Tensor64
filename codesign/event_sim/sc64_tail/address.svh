// The row, requested column, streaming column and collector have
// mutually exclusive issue slots. Drive the existing output registers
// without routing state -> four command bits -> decoded address.
wire issue_row = state == S_IDLE && !pending_refresh && mem_bus.request;
wire issue_col = state == S_ACTIVE && !(pending_refresh && precharge_valid) &&
                 mem_bus.request && request_in_current_active_bank_row;
wire issue_collect_row = in_burst && burst_step == 4'd1;
wire [14:0] issue_address =
    ({15{issue_row}} & mem_bus.address[25:11]) |
    ({15{issue_collect_row}} & burst_address[25:11]) |
    ({15{issue_col}} & {mem_bus.address[25:24], 3'b000, mem_bus.address[10:1]}) |
    ({15{stream_issue}} & {mem_bus.address[25:24], 3'b000, stream_col}) |
    ({15{burst_take}} & {burst_address[25:24], 3'b000, burst_address[10:1]}) |
    {4'd0, sdram_next_cmd == CMD_PRE, 10'd0} |
    {8'd0, CAS_LATENCY & {3{sdram_next_cmd == CMD_MRS}}, 4'd0};

always_ff @(posedge clk) {sdram_ba, sdram_a} <= issue_address;

`ifdef VERILATOR
// Compare *every* cycle, including idle, init, refresh and precharge.
// The reference signal comes from the unmodified command case.
always_ff @(posedge clk) begin
    if (!reset && {sdram_ba, sdram_a} !== expected_address)
        $fatal(1, "SDRAM address mismatch: %h != %h", {sdram_ba, sdram_a}, expected_address);
end
`endif
