// Experimental read continuation in sd_list. The producer sets bit 12 of
// SD_DAT only when a contiguous following read would be useful. We still
// check the published successor and the 33-bit LBA sum in the controller.
// The ring remains single-read-port. Its read path is free during S_WAIT.
logic [5:0] successor;
logic [8:0] ring_address;
logic [7:0] count_m1;
logic [16:0] end_half;
logic [2:0] peek;
logic requested, address_ok, matched, carried;
wire half_ok = end_half[15:0] == ring_out;

assign successor = head + 6'd1;
always_comb begin
    ring_address = {head, word};
    if (state == S_WAIT && requested && successor != tail) begin
        case (peek)
            0: ring_address = {successor, 3'd7}; // next low half
            1: ring_address = {head, 3'd6};      // current high half
            2: ring_address = {successor, 3'd6};
            default: ring_address = {successor, 3'd1};
        endcase
    end
end

// No unpublished ring entry can affect the decision. If the next job is
// posted too late to hold the last block, the ordinary CMD12 path wins.
always_ff @(posedge clk) begin
    if (state == S_WORD && !seq_write && word == 3'd1) begin
        requested <= ring_out[12] && ring_out[3:0] == 4'd5 && |ring_out[11:4];
        count_m1 <= ring_out[11:4];
    end
    // Reuse a single carry chain and a single equality check. The low
    // half adds count_m1+1. The high half adds only the carry. HEAD
    // still owns the current job when the high word is read back.
    if ((state == S_WORD && !seq_write && word == 3'd7) || (state == S_WAIT && peek == 2))
        end_half <= {1'b0, ring_out} + {9'd0, count_m1} +
                    {16'd0, state != S_WAIT || end_half[16]};
    if (reset || state != S_WAIT || !requested || successor == tail) begin
        peek <= 0;
    end else begin
        case (peek)
            0: peek <= 1;
            1: begin address_ok <= half_ok; count_m1 <= 0; peek <= 2; end
            2: peek <= 3;
            3: begin address_ok <= address_ok && half_ok && !end_half[16]; peek <= 4; end
            4: peek <= 5;
            default: ;
        endcase
    end
end

// Keep grant registered through the handoff. Avoid feeding a combinational
// state decode into the final-block clock-stop path. A late match without
// an actual clock hold still executes CMD12. Abort also releases the clock.
always_ff @(posedge clk) begin
    if (reset || stop || off || state == S_STOP || state == S_ABORT_DMA ||
        (state == S_COMMAND && !seq_write))
        matched <= 0;
    else if (state == S_WAIT && peek == 4)
        matched <= address_ok && ring_out[3:0] == 4'd5 && |ring_out[11:4] && successor != tail;
end
assign hold_last = matched;
wire follow_now = matched && clock_held;
