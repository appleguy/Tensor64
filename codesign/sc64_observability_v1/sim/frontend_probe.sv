// SPDX-License-Identifier: GPL-3.0-or-later
// A bound interface probe: widths must resolve without implicit wires.
module frontend_probe(
    input clk, reset, request, write,
    input [1:0] mask,
    input [26:0] address,
    input [15:0] wdata,
    output ack,
    output [15:0] rdata,
    output cs,ras,cas,we,
    output [1:0] ba,dqm,
    output [12:0] a,
    inout [15:0] dq
);
    mem_bus bus();
    assign bus.request=request;
    assign bus.write=write;
    assign bus.wmask=mask;
    assign bus.address=address;
    assign bus.wdata=wdata;
    assign ack=bus.ack;
    assign rdata=bus.rdata;
    memory_sdram dut(.clk(clk),.reset(reset),.mem_bus(bus),
        .sdram_cs(cs),.sdram_ras(ras),.sdram_cas(cas),.sdram_we(we),
        .sdram_ba(ba),.sdram_a(a),.sdram_dqm(dqm),.sdram_dq(dq));
endmodule
