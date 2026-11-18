`timescale 1ns/1ps
// End and final strobe together: raw must freeze the incremented total,
// summary must count at the same edge; an empty window contributes nothing.
module counter_boundary_tb;
 reg clk=0; always #5 clk=~clk;
 reg reset=1, start_window=0, end_window=0, strobe_read=0, strobe_write=0;
 reg fifo_wait=0, fifo_failure=0, mmio_write=0;
 reg [31:0] start_address=32'h10000020;
 reg [5:0] mmio_addr=0;
 wire [5:0] mmio_write_addr=mmio_addr;
 reg [15:0] mmio_wdata=0;
 wire [15:0] mmio_rdata;
 n64_profiler dut(.*);
 task step; begin @(negedge clk); end endtask
 task wr(input [5:0] a,input [15:0] v); begin
  mmio_addr=a; mmio_wdata=v; mmio_write=1; step; mmio_write=0;
 end endtask
 task check_reg(input [5:0] a,input [15:0] v); begin
  mmio_addr=a; #1;
  if (mmio_rdata!==v) $fatal(1,"register %h got %h expected %h",a,mmio_rdata,v);
 end endtask
 task check_ram(input [10:0] index,input [15:0] v); begin
  wr(2,index); repeat(2) step; check_reg(4,v);
 end endtask
 task window(input integer beats); begin
  start_window=1; step; start_window=0;
  if (beats>1) begin strobe_read=1; repeat(beats-1) step; end
  strobe_read=(beats>0); end_window=1; step;
  strobe_read=0; end_window=0;
 end endtask
 initial begin
  step; reset=0;
  wr(0,1); window(0); window(3); repeat(18) step;
  check_reg(6,1); check_ram(0,16'h0001); check_ram(14,6); check_ram(15,0);
  wr(0,2); wr(0,5);
  window(3); window(0); window(1); check_reg(6,0);
  wr(0,2); repeat(18) step;
  check_reg(6,1); check_ram(0,16'h0002); check_ram(2,2);
  check_ram(14,8); check_ram(15,0);
  $display("raw and summary same-edge counter boundary PASS"); $finish;
 end
endmodule
