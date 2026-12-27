// Experimental read continuation in sd_list. The producer sets bit 12 of
// SD_DAT only when a contiguous following read would be useful. We still
// check the published successor and the 33-bit LBA sum in the controller.
// The ring remains single-read-port. Its read path is free during S_WAIT.
logic [5:0] successor;
logic [8:0] ring_address;
logic [7:0] count_m1;
logic [16:0] end_lo;
logic [2:0] peek;
logic requested, read_next, upper_ok, matched, carried;

assign successor = head + 6'd1;
always_comb begin
    ring_address = {head, word};
    if (state == S_WAIT && requested && successor != tail) begin
        case (peek)
            0: ring_address = {successor, 3'd1};
            1: ring_address = {successor, 3'd6};
            default: ring_address = {successor, 3'd7};
        endcase
    end
end

// No unpublished ring entry can affect the decision. If the next job is
// posted too late to hold the last block, the ordinary CMD12 path wins.
always_ff @(posedge clk) begin
    if (state == S_WORD && !seq_write) begin
        if (word == 3'd1) begin
            requested <= ring_out[12] && ring_out[3:0] == 4'd5 && |ring_out[11:4];
            count_m1 <= ring_out[11:4];
        end
        if (word == 3'd7)
            end_lo <= {1'b0, ring_out} + {9'd0, count_m1} + 17'd1;
    end
    if (reset || state != S_WAIT || !requested || successor == tail) begin
        peek <= 0;
    end else begin
        case (peek)
            0: peek <= 1;
            1: begin read_next <= ring_out[3:0] == 4'd5 && |ring_out[11:4]; peek <= 2; end
            2: begin
                // high retains this descriptor's argument throughout WAIT.
                // Keep the carry bit to reject 0xffffffff -> 0 wraparound.
                upper_ok <= ({1'b0, high} + {16'd0, end_lo[16]}) == {1'b0, ring_out};
                peek <= 3;
            end
            3: peek <= 4;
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
    else if (state == S_WAIT && peek == 3)
        matched <= read_next && upper_ok && end_lo[15:0] == ring_out && successor != tail;
end
assign hold_last = matched;
wire follow_now = matched && clock_held;
