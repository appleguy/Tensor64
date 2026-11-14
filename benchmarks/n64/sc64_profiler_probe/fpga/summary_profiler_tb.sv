`timescale 1ns/1ps
// 4 KiB: physical reference uses 8 x 512-byte ALEL..end_op windows.
// Also stress 10 uneven windows with the same total using -PWINDOWS=10.
module summary_profiler_tb #(parameter integer WINDOWS=8);
 reg clk=0; always #5 clk=~clk;
 reg reset=1,start_window=0,end_window=0,strobe_read=0,strobe_write=0;
 reg fifo_wait=0,fifo_failure=0,mmio_write=0;
 reg [31:0] start_address=32'h10210000;
 reg [5:0] mmio_addr=0; wire [5:0] mmio_write_addr=mmio_addr;
 reg [15:0] mmio_wdata=0; wire [15:0] mmio_rdata;
 n64_profiler dut(.*);
 integer i,j,words;
 task step; begin @(negedge clk); end endtask
 task wr(input [5:0] a,input [15:0] v);
  begin mmio_addr=a;mmio_wdata=v;mmio_write=1;step;mmio_write=0;end
 endtask
 task check(input [5:0] a,input [15:0] v);
  begin mmio_addr=a; #1; if(mmio_rdata!==v)
   $fatal(1,"summary reg %h got %h want %h",a,mmio_rdata,v); end
 endtask
 task check_ram(input [10:0] index,input [15:0] value);
  begin wr(2,index);repeat(2) step;check(4,value);end
 endtask
 initial begin
  step;reset=0;wr(0,16'h0005); // bit 0 arm; bit 2 summarize
  check(0,16'h0002);
  // Eight 512-byte windows as physically measured, or 8*410 + 2*408.
  // Deliberately no 16-clock serialization gap between windows.
  for(i=0;i<WINDOWS;i=i+1) begin
   words=(WINDOWS==8)?256:((i<8)?205:204);
   start_address=32'h10210000+((WINDOWS==8)?(i<<9):(i<<8));
   start_window=1;step;start_window=0;
   for(j=0;j<words;j=j+1) begin
    strobe_read=1;step;strobe_read=0;step;
   end
   end_window=1;step;end_window=0;step;
   if(dut.seq!==(i+1)) $fatal(1,"window count %0d after %0d",dut.seq,i);
   if(dut.loss!==0 || dut.records!==0 || dut.busy!==0)
    $fatal(1,"lost/dumped during acquisition at window %0d",i);
  end
  if(dut.byte_count!==4096 || !dut.summary_seen) $fatal(1,"bytes");
  if(dut.first_tick===0 || dut.last_tick<=dut.first_tick) $fatal(1,"span");
  if(dut.addr!==32'h10210000) $fatal(1,"first address");
  wr(0,2); // disarm -> serialize exactly one summary
  repeat(18) step;
  check(0,0);check(6,1);check(8,0);check(10,0);
  check(12,0);check(16,0);check(32,0);check(40,0);
  check_ram(0,16'h0002); // v2 summary, word2/3 = complete window_count
  check_ram(2,WINDOWS);check_ram(3,0);
  check_ram(12,16'h0000);check_ram(13,16'h1021);
  check_ram(14,4096);check_ram(15,0);
  check_ram(2,WINDOWS); // readback stable across MMIO operations
  $display("4KiB multi-window summary PASS windows=%0d bytes=4096 loss=0 records=1", WINDOWS);
  $finish;
 end
endmodule
