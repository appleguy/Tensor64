// Experimental read continuation in sd_list. The producer sets bit 12 of
// SD_DAT only when a contiguous following read would be useful. We still
// check the published successor and the 33-bit LBA sum in the controller.
// The ring remains single-read-port. Its read path is free during S_WAIT.
logic [5:0] successor;
logic [8:0] ring_address;
logic [8:0] run_length;
logic [32:0] run_end;
logic [15:0] next_upper;
logic [2:0] peek;
logic requested, read_next, matched, carried;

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
            run_length <= {1'b0, ring_out[11:4]} + 9'd1;
        end
        if (word == 3'd7)
            run_end <= {1'b0, high, ring_out} + {24'd0, run_length};
    end
    if (reset || state != S_WAIT || !requested || successor == tail) begin
        peek <= 0;
        matched <= 0;
    end else begin
        case (peek)
            0: peek <= 1;
            1: begin read_next <= ring_out[3:0] == 4'd5 && |ring_out[11:4]; peek <= 2; end
            2: begin next_upper <= ring_out; peek <= 3; end
            3: begin
                matched <= read_next && run_end == {1'b0, next_upper, ring_out};
                peek <= 4;
            end
            default: ;
        endcase
    end
end

// The data engine holds the clock only after the final block. A stop,
// command error or abort must also let CMD12 make forward progress.
assign hold_last = on && !error && !stop && !off &&
    ((state == S_WAIT && matched) || (carried && state <= S_COMMAND));
wire follow_now = hold_last && clock_held && !dat_busy && multi;
