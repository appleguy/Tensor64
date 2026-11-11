`timescale 1ns/1ps
module pi_integration_tb;
 reg clk=0; always #5 clk=~clk;
 reg reset=1,nreset=0,nmi=1,alel=0,aleh=1,rd=1,wr=1,drive=1;
 reg [15:0] val=0; tri [15:0] ad0,ad1; wire oe0,oe1; wire [15:0] o0,o1; assign ad0=oe0?o0:16'hzzzz; assign ad1=oe1?o1:16'hzzzz;
 assign ad0=drive?val:16'hzzzz; assign ad1=drive?val:16'hzzzz;
 mem_bus m0(); mem_bus m1(); n64_reg_bus r0(); n64_reg_bus r1(); n64_scb s0(); n64_scb s1();
 assign m0.ack=m0.request; assign m1.ack=m1.request;
 assign m0.rdata=m0.address[15:0] ^ 16'h95a7; assign m1.rdata=m1.address[15:0] ^ 16'h95a7;
 assign r0.cfg_rdata=16'h5aa5; assign r0.dd_rdata=16'h5aa5; assign r0.flashram_rdata=16'h5aa5;
 assign r1.cfg_rdata=16'h5aa5; assign r1.dd_rdata=16'h5aa5; assign r1.flashram_rdata=16'h5aa5;
 n64_pi dut(.clk(clk),.reset(reset),.mem_bus(m0),.reg_bus(r0),.n64_scb(s0),.n64_reset(nreset),.n64_nmi(nmi),.n64_pi_alel(alel),.n64_pi_aleh(aleh),.n64_pi_read(rd),.n64_pi_write(wr),.n64_pi_ad_in(ad0),.n64_pi_ad_oe_o(oe0),.n64_pi_ad_out_o(o0));
 baseline_pi base(.clk(clk),.reset(reset),.mem_bus(m1),.reg_bus(r1),.n64_scb(s1),.n64_reset(nreset),.n64_nmi(nmi),.n64_pi_alel(alel),.n64_pi_aleh(aleh),.n64_pi_read(rd),.n64_pi_write(wr),.n64_pi_ad_in(ad1),.n64_pi_ad_oe_o(oe1),.n64_pi_ad_out_o(o1));
 task clocks(input integer n); repeat(n) @(negedge clk); endtask
 task address(input [31:0] a); begin
  drive=1; val=a[31:16]; aleh=1; alel=1; clocks(8);
  val=a[15:0]; aleh=0; alel=1; clocks(8);
  aleh=0; alel=0; clocks(8);
 end endtask
 task done_window; begin rd=1;wr=1; aleh=1;alel=0;drive=0;clocks(10); end endtask
 integer fast_bad=0, stock_bad=0, samples=0;
 task read_block(input [31:0] a, input integer phase, input integer low_ns);
 integer i; reg [15:0] expected;
 begin
  address(a); drive=0; clocks(16); #(phase);
  for(i=0;i<16;i=i+1) begin
   expected=(a[15:0]+2*i)^16'h95a7;
   rd=0; #(low_ns-1);
   if(ad0!==expected) fast_bad=fast_bad+1;
   if(ad1!==expected) stock_bad=stock_bad+1;
   samples=samples+1;
   #1; rd=1; #32;
  end
  done_window();
 end endtask
 initial begin
  s0.bootloader_enabled=0;s1.bootloader_enabled=0;s0.rom_write_enabled=0;s1.rom_write_enabled=0;
  s0.rom_shadow_enabled=0;s1.rom_shadow_enabled=0;s0.rom_extended_enabled=0;s1.rom_extended_enabled=0;
  s0.sram_enabled=0;s1.sram_enabled=0;s0.sram_banked=0;s1.sram_banked=0;s0.flashram_enabled=0;s1.flashram_enabled=0;
  s0.dd_enabled=0;s1.dd_enabled=0;s0.ddipl_enabled=0;s1.ddipl_enabled=0;s0.flashram_read_mode=0;s1.flashram_read_mode=0;
  s0.cfg_unlock=1;s1.cfg_unlock=1;
  clocks(5); reset=0; nreset=1; clocks(12);
  for(integer p=0;p<10;p=p+1) begin
   read_block(32'h10001234,p,48); read_block(32'h10005678,p,48);
  end
  $display("samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0) $fatal(1,"fast data error");
  if(stock_bad==0) $fatal(1,"no distinction from stock");
  fast_bad=0; stock_bad=0; samples=0;
  for(integer p=0;p<10;p=p+1) begin
   read_block(32'h10001234,p,64); read_block(32'h10005678,p,64);
  end
  $display("six-cycle samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0 || stock_bad!=0) $fatal(1,"six-cycle data error");
  $finish;
 end
endmodule
