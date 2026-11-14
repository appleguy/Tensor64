`timescale 1ns/1ps
module integrated_profiler_tb;
 reg clk=0; always #5 clk=~clk;
 reg reset=1,start_window=0,end_window=0,strobe_read=0,strobe_write=0,fifo_wait=0,fifo_failure=0,mmio_write=0;
 reg [31:0] start_address=32'h10001234; reg [5:0] mmio_addr=0; wire [5:0] mmio_write_addr = mmio_addr; reg [15:0] mmio_wdata=0; wire [15:0] mmio_rdata;
 n64_profiler dut(.*);
 task step; begin @(negedge clk); end endtask
 task wr(input [5:0] a,input [15:0] v); begin mmio_addr=a; mmio_wdata=v; mmio_write=1; step; mmio_write=0; end endtask
 task check(input [5:0] a,input [15:0] v); begin mmio_addr=a; #1; if(mmio_rdata!==v) $fatal(1,"reg %h got %h want %h",a,mmio_rdata,v); end endtask
 task burst; begin start_window=1; step; start_window=0; strobe_read=1; fifo_wait=1; step; fifo_wait=0; fifo_failure=1; step; strobe_read=0; fifo_failure=0; end_window=1; step; end_window=0; end endtask
 initial begin
  step; reset=0; wr(0,1); burst; repeat(18) step; check(6,1); check(8,0); check(12,1); check(16,1);
  wr(2,0); repeat(2) step; check(4,16'h0c01);
  wr(2,12); repeat(2) step; check(4,16'h1234); wr(2,13); repeat(2) step; check(4,16'h1000);
  wr(2,14); repeat(2) step; check(4,4);
  burst; burst; repeat(20) step; check(6,2); check(8,1);
  wr(0,2); check(0,0); wr(20,16'hbabe); check(20,16'hbabe);
  wr(0,1); repeat(128) begin burst; repeat(17) step; end
  check(6,128); check(8,0); burst; repeat(18) step; check(6,128); check(8,1);
  if(dut.first_loss==0 || dut.last_loss!=dut.first_loss) $fatal(1,"loss timestamps");
  wr(0,2); burst; repeat(18) step; check(6,128); check(8,1);
  $display("integrated profiler unit PASS"); $finish;
 end
endmodule
