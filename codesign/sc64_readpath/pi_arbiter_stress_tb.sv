`timescale 1ns/1ps
// Real SC64 memory_arbiter, independently clocked PI transaction stimulus.
// Uses DOM1 (LAT,PWD,PGS,RLS)=(5,4,15,0) nominal 80/16ns /RD timing;
// ALEH/ALEL modeled with explicit 100MHz-clock address phases.
module pi_arbiter_stress_tb;
 reg clk=0; always #5 clk=~clk;
 reg reset=1,nreset=0,nmi=1,alel=0,aleh=1,rd=1,wr=1,drive=1;
 reg [15:0] val=0;
 tri [15:0] ad0,ad1; wire oe0,oe1; wire [15:0] o0,o1;
 assign ad0=oe0?o0:16'hzzzz; assign ad1=oe1?o1:16'hzzzz;
 assign ad0=drive?val:16'hzzzz; assign ad1=drive?val:16'hzzzz;
 mem_bus m0(); mem_bus m1(); n64_reg_bus r0(); n64_reg_bus r1(); n64_scb s0(); n64_scb s1();
 mem_bus cfg0(); mem_bus usb0(); mem_bus sd0(); mem_bus sm0(); mem_bus fm0(); mem_bus bm0();
 mem_bus cfg1(); mem_bus usb1(); mem_bus sd1(); mem_bus sm1(); mem_bus fm1(); mem_bus bm1();
 reg mem_enable=0;
 assign cfg0.request=0; assign usb0.request=0; assign sd0.request=0;
 assign cfg1.request=0; assign usb1.request=0; assign sd1.request=0;
 assign fm0.ack=0; assign bm0.ack=0; assign fm1.ack=0; assign bm1.ack=0;
 assign fm0.rdata=0; assign bm0.rdata=0; assign fm1.rdata=0; assign bm1.rdata=0;
 assign sm0.ack=sm0.request && mem_enable;
 assign sm1.ack=sm1.request && mem_enable;
 function automatic [15:0] mem_data(input [16:0] a);
  return a[15:0] ^ (a[16] ? 16'h3c3c : 16'h0000) ^ 16'h95a7;
 endfunction
 assign sm0.rdata=mem_data(sm0.address[16:0]);
 assign sm1.rdata=mem_data(sm1.address[16:0]);
 assign r0.cfg_rdata=16'h5aa5; assign r0.dd_rdata=16'h5aa5; assign r0.flashram_rdata=16'h5aa5;
 assign r1.cfg_rdata=16'h5aa5; assign r1.dd_rdata=16'h5aa5; assign r1.flashram_rdata=16'h5aa5;
 memory_arbiter a0(.clk(clk),.reset(reset),.n64_scb(s0),.n64_bus(m0),.cfg_bus(cfg0),.usb_dma_bus(usb0),.sd_dma_bus(sd0),.sdram_mem_bus(sm0),.flash_mem_bus(fm0),.bram_mem_bus(bm0));
 memory_arbiter a1(.clk(clk),.reset(reset),.n64_scb(s1),.n64_bus(m1),.cfg_bus(cfg1),.usb_dma_bus(usb1),.sd_dma_bus(sd1),.sdram_mem_bus(sm1),.flash_mem_bus(fm1),.bram_mem_bus(bm1));
 n64_pi dut(.clk(clk),.reset(reset),.mem_bus(m0),.reg_bus(r0),.n64_scb(s0),.n64_reset(nreset),.n64_nmi(nmi),.n64_pi_alel(alel),.n64_pi_aleh(aleh),.n64_pi_read(rd),.n64_pi_write(wr),.n64_pi_ad_in(ad0),.n64_pi_ad_oe_o(oe0),.n64_pi_ad_out_o(o0));
 baseline_pi base(.clk(clk),.reset(reset),.mem_bus(m1),.reg_bus(r1),.n64_scb(s1),.n64_reset(nreset),.n64_nmi(nmi),.n64_pi_alel(alel),.n64_pi_aleh(aleh),.n64_pi_read(rd),.n64_pi_write(wr),.n64_pi_ad_in(ad1),.n64_pi_ad_oe_o(oe1),.n64_pi_ad_out_o(o1));
 task clocks(input integer n); repeat(n) @(negedge clk); endtask
 task address(input [31:0] a);
 begin
  drive=1; val=a[31:16]; aleh=1; alel=1; clocks(8);
  val=a[15:0]; aleh=0; alel=1; clocks(8);
  aleh=0; alel=0; clocks(8);
 end endtask
 task done_window;
 begin rd=1; wr=1; aleh=1; alel=0; drive=0; clocks(10); end endtask
 integer checked_words=0, checked_bursts=0, forced_restarts=0, reset_restarts=0, boundary_cases=0;
 integer cpu_bursts=0, dma_bursts=0, sector_bursts=0, ring_bursts=0;
 integer fast_first=-1, stock_first=-1;
 reg [31:0] rng, seed=32'h6d624eb7, a,old_a;
 integer n,phase;
 task consume(input [31:0] start, input integer words, input integer shift_ns);
 reg [16:0] expected_addr; reg [15:0] expected;
 begin
  #(shift_ns);
  for(integer i=0;i<words;i=i+1) begin
   expected_addr=start[16:0]+(2*i); expected=mem_data(expected_addr);
   rd=0; #79;
   if(ad0!==expected || ad1!==expected) begin
    $display("FAIL burst=%0d index=%0d addr=%h fast=%h stock=%h want=%h",checked_bursts,i,expected_addr,ad0,ad1,expected);
    $fatal(1,"return word mismatch");
   end
   checked_words=checked_words+1;
   #1; rd=1; #16;
  end
  done_window(); checked_bursts=checked_bursts+1;
 end endtask
 task ordinary_burst(input [31:0] start, input integer words, input integer shift_ns);
 begin mem_enable=1; address(start); drive=0; clocks(8); consume(start,words,shift_ns); end endtask
 task stalled_restart(input [31:0] from_addr, input [31:0] to_addr, input integer words, input integer shift_ns, input integer release_clocks, input bit reset_n64);
 begin
  mem_enable=0; address(from_addr); drive=0; clocks(12);
  if(!sm0.request || !sm1.request) $fatal(1,"old arbiter request missing before flush");
  rd=0; #80; rd=1; done_window();
  if(reset_n64) begin nreset=0; clocks(8); nreset=1; clocks(8); reset_restarts=reset_restarts+1; end
  address(to_addr); drive=0;
  clocks(release_clocks); mem_enable=1; clocks(8-release_clocks);
  consume(to_addr,words,shift_ns); forced_restarts=forced_restarts+1;
 end endtask
 // Release the held backend response at each cycle around the new ALEL
 // transition, including before, on, and after the synchronous FIFO flush.
 task boundary_restart(input integer offset_cycle);
 reg [31:0] from_addr,to_addr;
 begin
  from_addr=32'h10002240+(offset_cycle*16);
  to_addr=32'h10005f00+(offset_cycle*16);
  mem_enable=0; address(from_addr); drive=0; clocks(12);
  if(!sm0.request || !sm1.request) $fatal(1,"boundary test old arbiter request missing");
  rd=0; #80; rd=1; done_window();
  drive=1; val=to_addr[31:16]; aleh=1; alel=1; clocks(8);
  val=to_addr[15:0]; aleh=0; alel=1; clocks(8);
  aleh=0; alel=0;
  for(integer step=0;step<8;step++) begin
   if(step==offset_cycle) mem_enable=1;
   clocks(1);
  end
  drive=0; clocks(8); consume(to_addr,1,0);
  boundary_cases=boundary_cases+1;
 end endtask
 initial begin
  if(!$value$plusargs("SEED=%h",seed)) seed=32'h6d624eb7;
  rng=seed;
  s0.bootloader_enabled=0;s1.bootloader_enabled=0;s0.rom_write_enabled=0;s1.rom_write_enabled=0;
  s0.rom_shadow_enabled=0;s1.rom_shadow_enabled=0;s0.rom_extended_enabled=0;s1.rom_extended_enabled=0;
  s0.sram_enabled=0;s1.sram_enabled=0;s0.sram_banked=0;s1.sram_banked=0;s0.flashram_enabled=0;s1.flashram_enabled=0;
  s0.dd_enabled=0;s1.dd_enabled=0;s0.ddipl_enabled=0;s1.ddipl_enabled=0;s0.flashram_read_mode=0;s1.flashram_read_mode=0;
  s0.cfg_unlock=1;s1.cfg_unlock=1;
  clocks(5); reset=0; nreset=1; clocks(12);
  // Set prior output to C, distinct from A and B. Stalled A is aborted.
  ordinary_burst(32'h1000173a,1,0);
  mem_enable=0; address(32'h10002468); drive=0; clocks(16);
  if(!sm0.request || !sm1.request || sm0.address[16:0]!==17'h02468 || sm1.address[16:0]!==17'h02468)
   $fatal(1,"old request A not owned by arbiter");
  rd=0; #80; rd=1; done_window();
  address(32'h10005678); drive=0;
  if(sm0.address[16:0]!==17'h02468 || sm1.address[16:0]!==17'h02468)
   $fatal(1,"arbiter did not retain old request across new address latch");
  mem_enable=1; clocks(24); rd=0;
  for(integer k=1;k<=7;k=k+1) begin
   #10;
   if(ad0===mem_data(17'h02468) && fast_first<0) fast_first=k;
   if(ad1===mem_data(17'h02468) && stock_first<0) stock_first=k;
  end
  #9;
  $display("EXPOSURE ticks_after_rd_fall fast=%0d stock=%0d tick_ns=10",fast_first,stock_first);
  $display("STALE_CASE fast=%h stock=%h old=%h new=%h",ad0,ad1,mem_data(17'h02468),mem_data(17'h05678));
  if($test$plusargs("LEGACY")) begin
   if(ad0!==mem_data(17'h02468) || ad1!==mem_data(17'h02468) || fast_first<0 || stock_first<0)
    $fatal(1,"pre-fix stale reproduction absent");
   $display("LEGACY PASS stale fast_earlier_ticks=%0d",stock_first-fast_first);
   $finish;
  end else begin
  if(ad0!==mem_data(17'h05678) || ad1!==mem_data(17'h05678) || fast_first>=0 || stock_first>=0)
   $fatal(1,"old arbiter response leaked to new PI FIFO");
  #1; rd=1; done_window();
  ordinary_burst(32'h10001122,1,0);
  ordinary_burst(32'h10003220,16,4);
  ordinary_burst(32'h1000ff00,16,7);
  ordinary_burst(32'h1001fff8,12,2);
  stalled_restart(32'h10003564,32'h1000d812,16,3,0,0);
  stalled_restart(32'h1001fffe,32'h10001000,1,6,6,0);
  stalled_restart(32'h10007892,32'h1001fffa,8,2,4,1);
  for(integer phase_edge=0;phase_edge<8;phase_edge++) boundary_restart(phase_edge);
  $display("DIRECTED PASS bursts=%0d words=%0d forced=%0d reset=%0d boundary=%0d",checked_bursts,checked_words,forced_restarts,reset_restarts,boundary_cases);
  for(integer j=0;j<10000;j=j+1) begin
   rng=rng^(rng<<13); rng=rng^(rng>>17); rng=rng^(rng<<5);
   phase=int'(rng%10);
   case(j%4)
    0: begin a=32'h10000000 | (rng & 32'h0001fffe); n=1; cpu_bursts=cpu_bursts+1; end
    1: begin a=32'h10000000 | (rng & 32'h0001ff00); n=16; dma_bursts=dma_bursts+1; end
    2: begin a=32'h1001fff0 | (rng & 32'h0000000e); n=8; ring_bursts=ring_bursts+1; end
    default: begin a=32'h10000000 | (rng & 32'h0001fffe); n=2+int'((rng>>16)%19); sector_bursts=sector_bursts+1; end
   endcase
   old_a=32'h10000000 | ((rng ^ 32'h0000a55a) & 32'h0001fffe);
   if(j%11==0) stalled_restart(old_a,a,n,phase,int'((rng>>21)%7),(j%99==0));
   else ordinary_burst(a,n,phase);
  end
  $display("STRESS PASS bursts=%0d words=%0d failures=0 cpu=%0d dma=%0d ring=%0d other=%0d forced=%0d reset=%0d seed=%08h",checked_bursts,checked_words,cpu_bursts,dma_bursts,ring_bursts,sector_bursts,forced_restarts,reset_restarts,seed);
  $finish;
  end // fixed variants only
 end
endmodule
