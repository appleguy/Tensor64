// SPDX-License-Identifier: GPL-3.0-or-later
// Small widths accelerate real carry, wrap and age saturation boundary tests.
module unit_top #(parameter WIDTH=4, AGE_WIDTH=4)(
    input clk,reset,arm,freeze,
    input [11:0] raw,owned,done,
    input [5:0] bytes_done,
    input [2:0] pending,
    input [31:0] flags,
    input [6:0] index,
    output [2463:0] bank,
    output [95:0] ages,
    output [76:0] overflow,
    output [2:0] clipped,
    output active,valid,partial,
    output [15:0] sequence_id,
    output [31:0] data
);
    sc64_observe #(.TARGETS(7),.WIDTH(WIDTH),.AGE_WIDTH(AGE_WIDTH)) obs(
        .clk(clk),.reset(reset),.arm(arm),.freeze(freeze),.raw(raw),.owned(owned),.done(done),
        .sd_bytes(bytes_done),.pi_pending(pending),
        .pi_busy(flags[0]),.sd_busy(flags[1]),.pi_sdram(flags[2]),.pi_flash(flags[3]),
        .read_wait(flags[4]),.read_empty(flags[5]),.read_repeat(flags[6]),
        .write_wait(flags[7]),.write_full(flags[8]),.write_repeat(flags[9]),
        .service(flags[12:10]),.sd_full(flags[13]),.sd_overflow(flags[14]),
        .sd_clock_stop(flags[15]),.sd_error(flags[16]),.sd_start(flags[17]),.sd_stop(flags[18]),
        .index(index),.data(data),.active(active),.valid(valid),.sequence_id(sequence_id),
        .overflow(overflow),.clipped(clipped),.partial(partial),.bank(bank),.ages(ages));
endmodule
