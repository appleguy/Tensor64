`timescale 1ns/1ps
module pi_arbiter_tb;
 reg clk=0; always #5 clk=~clk;
 reg reset=1,nreset=0,nmi=1,alel=0,aleh=1,rd=1,wr=1,drive=1;
 reg delay_rd=0, pad_timing=0;
 wire rd_delayed, rd_pad; assign #10 rd_delayed=rd; assign #2 rd_pad=rd;
 wire dut_rd = delay_rd ? rd_delayed : (pad_timing ? rd_pad : rd);
 reg [15:0] val=0; tri [15:0] ad0,ad1; wire oe0,oe1; wire [15:0] o0,o1, po0,po1; wire pe0,pe1;
 assign #4 po0=o0; assign #4 po1=o1; assign #4 pe0=oe0; assign #4 pe1=oe1;
 assign ad0=(pad_timing?pe0:oe0)?(pad_timing?po0:o0):16'hzzzz;
 assign ad1=(pad_timing?pe1:oe1)?(pad_timing?po1:o1):16'hzzzz;
 assign ad0=drive?val:16'hzzzz; assign ad1=drive?val:16'hzzzz;
 mem_bus m0(); mem_bus m1(); n64_reg_bus r0(); n64_reg_bus r1(); n64_scb s0(); n64_scb s1();
 reg mem_enable=0;
 mem_bus cfg0(); mem_bus usb0(); mem_bus sd0(); mem_bus sm0(); mem_bus fm0(); mem_bus bm0();
 mem_bus cfg1(); mem_bus usb1(); mem_bus sd1(); mem_bus sm1(); mem_bus fm1(); mem_bus bm1();
 assign cfg0.request=0; assign usb0.request=0; assign sd0.request=0;
 assign cfg1.request=0; assign usb1.request=0; assign sd1.request=0;
 assign fm0.ack=0; assign bm0.ack=0; assign fm1.ack=0; assign bm1.ack=0;
 assign fm0.rdata=0; assign bm0.rdata=0; assign fm1.rdata=0; assign bm1.rdata=0;
 assign sm0.ack=sm0.request && mem_enable; assign sm1.ack=sm1.request && mem_enable;
 assign sm0.rdata=sm0.address[15:0] ^ 16'h95a7;
 assign sm1.rdata=sm1.address[15:0] ^ 16'h95a7;
 memory_arbiter a0(.clk(clk),.reset(reset),.n64_scb(s0),.n64_bus(m0),.cfg_bus(cfg0),.usb_dma_bus(usb0),.sd_dma_bus(sd0),.sdram_mem_bus(sm0),.flash_mem_bus(fm0),.bram_mem_bus(bm0));
 memory_arbiter a1(.clk(clk),.reset(reset),.n64_scb(s1),.n64_bus(m1),.cfg_bus(cfg1),.usb_dma_bus(usb1),.sd_dma_bus(sd1),.sdram_mem_bus(sm1),.flash_mem_bus(fm1),.bram_mem_bus(bm1));
 assign r0.cfg_rdata=16'h5aa5; assign r0.dd_rdata=16'h5aa5; assign r0.flashram_rdata=16'h5aa5;
 assign r1.cfg_rdata=16'h5aa5; assign r1.dd_rdata=16'h5aa5; assign r1.flashram_rdata=16'h5aa5;
 n64_pi dut(.clk(clk),.reset(reset),.mem_bus(m0),.reg_bus(r0),.n64_scb(s0),.n64_reset(nreset),.n64_nmi(nmi),.n64_pi_alel(alel),.n64_pi_aleh(aleh),.n64_pi_read(dut_rd),.n64_pi_write(wr),.n64_pi_ad_in(ad0),.n64_pi_ad_oe_o(oe0),.n64_pi_ad_out_o(o0));
 baseline_pi base(.clk(clk),.reset(reset),.mem_bus(m1),.reg_bus(r1),.n64_scb(s1),.n64_reset(nreset),.n64_nmi(nmi),.n64_pi_alel(alel),.n64_pi_aleh(aleh),.n64_pi_read(dut_rd),.n64_pi_write(wr),.n64_pi_ad_in(ad1),.n64_pi_ad_oe_o(oe1),.n64_pi_ad_out_o(o1));
 task clocks(input integer n); repeat(n) @(negedge clk); endtask
 task address(input [31:0] a); begin
  drive=1; val=a[31:16]; aleh=1; alel=1; clocks(8);
  val=a[15:0]; aleh=0; alel=1; clocks(8);
  aleh=0; alel=0; clocks(8);
 end endtask
 task done_window; begin rd=1;wr=1; aleh=1;alel=0;drive=0;clocks(10); end endtask
 initial begin
  s0.bootloader_enabled=0;s1.bootloader_enabled=0;s0.rom_write_enabled=0;s1.rom_write_enabled=0;
  s0.rom_shadow_enabled=0;s1.rom_shadow_enabled=0;s0.rom_extended_enabled=0;s1.rom_extended_enabled=0;
  s0.sram_enabled=0;s1.sram_enabled=0;s0.sram_banked=0;s1.sram_banked=0;s0.flashram_enabled=0;s1.flashram_enabled=0;
  s0.dd_enabled=0;s1.dd_enabled=0;s0.ddipl_enabled=0;s1.ddipl_enabled=0;s0.flashram_read_mode=0;s1.flashram_read_mode=0;
  s0.cfg_unlock=1;s1.cfg_unlock=1;
  clocks(5); reset=0; nreset=1; clocks(12);
  // Ordinary no-stall read is a positive data-integrity control.
  mem_enable=1; address(32'h10005678); drive=0; clocks(24);
  rd=0; #79;
  if(ad0!==(16'h5678^16'h95a7) || ad1!==ad0) $fatal(1,"arbiter control failed");
  #1; rd=1; done_window(); clocks(12); mem_enable=0;
  // Hold an SDRAM transaction for A across a PI abort and restart at B.
  address(32'h10002468); drive=0; clocks(16);
  if(!sm0.request || !sm1.request || sm0.address[15:0]!==16'h2468 || sm1.address[15:0]!==16'h2468)
   $fatal(1,"arbiter did not latch A");
  rd=0; #80; rd=1; done_window();
  address(32'h10005678); drive=0; clocks(16);
  if(sm0.address[15:0]!==16'h2468 || sm1.address[15:0]!==16'h2468)
   $fatal(1,"arbiter lost pending A");
  mem_enable=1; clocks(24); rd=0; #79;
  $display("real arbiter wait/flush fast=%h stock=%h old=%h new=%h",ad0,ad1,16'h2468^16'h95a7,16'h5678^16'h95a7);
  if(ad0!==ad1 || ad0!==(16'h2468^16'h95a7))
   $fatal(1,"real arbiter stale-response outcome changed");
  $display("arbiter hazard reproduced (not a data-integrity pass)");
  $finish;
 end
endmodule
