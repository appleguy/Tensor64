`timescale 1ns/1ps
module pi_integration_tb;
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
 reg mem_enable=1;
 assign m0.ack=m0.request && mem_enable; assign m1.ack=m1.request && mem_enable;
 reg latched_mem=0, seen0=0, seen1=0;
 reg [16:0] req0,req1;
 function automatic [15:0] mem_data(input [16:0] a);
  return a[15:0] ^ (a[16] ? 16'h3c3c : 16'h0000) ^ 16'h95a7;
 endfunction
 always @(posedge clk) begin
  if(!latched_mem) begin seen0<=0; seen1<=0; end
  else begin
   if(m0.ack) seen0<=0; else if(m0.request && !seen0) begin seen0<=1; req0<=m0.address[16:0]; end
   if(m1.ack) seen1<=0; else if(m1.request && !seen1) begin seen1<=1; req1<=m1.address[16:0]; end
  end
 end
 assign m0.rdata=mem_data(latched_mem && seen0 ? req0 : m0.address[16:0]);
 assign m1.rdata=mem_data(latched_mem && seen1 ? req1 : m1.address[16:0]);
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
 integer collision_differences=0, collision_incorrect=0, collisions=0;
 // Compare late data while a stalled first read recovers near the next
 // strobe; stock has only one wait bit and cannot queue arbitrary misses.
 task wait_collision(input integer phase, input integer release_offset);
 begin
  mem_enable=0; address(32'h10002468); drive=0; clocks(16); #(phase);
  rd=0;
  if (release_offset<64) begin
   #(release_offset); mem_enable=1; #(64-release_offset); rd=1; #16;
  end else begin
   #64; rd=1; #(release_offset-64); mem_enable=1; #(80-release_offset);
  end
  rd=0; #63;
  if(ad0 !== ad1) collision_differences=collision_differences+1;
  if(ad0 !== (16'h246a ^ 16'h95a7)) collision_incorrect=collision_incorrect+1;
  collisions=collisions+1; #1; rd=1; clocks(20); done_window();
 end endtask
 integer fast_bad=0, stock_bad=0, samples=0; reg [15:0] prev_output;
 task read_block(input [31:0] a, input integer phase, input integer low_ns, input integer high_ns, input integer setup_ns);
 integer i; reg [15:0] expected; reg [16:0] word_address;
 begin
  address(a); drive=0; clocks(16); #(phase);
  for(i=0;i<16;i=i+1) begin
   word_address=a[16:0]+2*i;
   expected=word_address[15:0]^(word_address[16] ? 16'h3c3c : 16'h0000)^16'h95a7;
   rd=0; #(low_ns-setup_ns);
   if(ad0!==expected) fast_bad=fast_bad+1;
   if(ad1!==expected) stock_bad=stock_bad+1;
   samples=samples+1;
   #(setup_ns); rd=1; #(high_ns);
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
   read_block(32'h10001234,p,48,32,1); read_block(32'h10005678,p,48,32,1);
  end
  $display("samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0) $fatal(1,"fast data error");
  if(stock_bad==0) $fatal(1,"no distinction from stock");
  fast_bad=0; stock_bad=0; samples=0;
  for(integer p=0;p<10;p=p+1) begin
   read_block(32'h10001234,p,64,32,1); read_block(32'h10005678,p,64,32,1);
  end
  $display("six-cycle samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0 || stock_bad!=0) $fatal(1,"six-cycle data error");
  // Project PI timing: (PWD+1) 16 ns low, RLS=0 approximated
  // as 16 ns high; sample timing and pad delay are not yet calibrated.
  fast_bad=0; stock_bad=0; samples=0;
  for(integer p=0;p<10;p=p+1) begin
   read_block(32'h10001234,p,64,16,1); read_block(32'h1001fff8,p,64,16,1);
  end
  $display("PWD3 RLS0 setup1 samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0) $fatal(1,"PWD3 RLS0 fast data error");
  fast_bad=0; stock_bad=0; samples=0;
  for(integer p=0;p<10;p=p+1) begin
   read_block(32'h10001234,p,80,16,1); read_block(32'h1001fff8,p,80,16,1);
  end
  $display("PWD4 RLS0 setup1 samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0 || stock_bad!=0) $fatal(1,"PWD4 RLS0 data error");
  // An assumed 17 ns setup budget probes the FPGA output deadline, not
  // a measured N64 sampling aperture.
  fast_bad=0; stock_bad=0; samples=0;
  for(integer p=0;p<10;p=p+1) begin
   read_block(32'h10001234,p,64,16,17); read_block(32'h1001fff8,p,64,16,17);
  end
  $display("PWD3 RLS0 setup17 samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0 || stock_bad==0) $fatal(1,"setup stress outcome changed");
  // Model a full 100 MHz clock of additional digital input latency.  This
  // bounds one late synchronized observation, not analog metastability.
  delay_rd=1; clocks(4);
  fast_bad=0; stock_bad=0; samples=0;
  for(integer p=0;p<10;p=p+1) begin
   read_block(32'h10001234,p,64,16,1); read_block(32'h10005678,p,64,16,1);
  end
  $display("PWD3 delayed-RD samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0) $fatal(1,"late sampled RD output error");
  delay_rd=0; clocks(4);
  // Rounded illustrative pad delays: 2 ns /RD input, 4 ns output and OE.
  // The output-enable path and external sample aperture remain uncalibrated.
  pad_timing=1; clocks(4);
  fast_bad=0; stock_bad=0; samples=0;
  for(integer p=0;p<10;p=p+1) begin
   read_block(32'h10001234,p,64,16,1); read_block(32'h10005678,p,64,16,1);
  end
  $display("PWD3 illustrative pads samples=%0d fast_bad=%0d stock_bad=%0d",samples,fast_bad,stock_bad);
  if(fast_bad!=0) $fatal(1,"padded read data error");
  pad_timing=0; clocks(4);
  for(integer ph=0;ph<10;ph=ph+1)
   for(integer off=0;off<80;off=off+1) wait_collision(ph,off);
  $display("wait/read collision samples=%0d different=%0d wrong_next=%0d",collisions,collision_differences,collision_incorrect);
  if(collision_differences!=0 || collision_incorrect!=0) $fatal(1,"wait collision data error");
  // Abandon a pending wait and begin a nonsequential window before memory
  // acknowledges; compare both controllers after the new FIFO fills.
  mem_enable=0; address(32'h10002468); drive=0; clocks(16);
  rd=0; #80; rd=1; done_window();
  address(32'h10005678); drive=0; mem_enable=1; clocks(24);
  rd=0; #79;
  $display("wait/flush fast=%h stock=%h expected=%h",ad0,ad1,16'h5678^16'h95a7);
  if(ad0!==ad1 || ad0!==(16'h5678^16'h95a7)) $fatal(1,"wait/flush data error");
  #1; rd=1; done_window();
  // Independently latch the old memory request before a nonsequential flush.
  // The memory returns that original address even if bus address changes.
  latched_mem=1; mem_enable=0; address(32'h10002468); drive=0; clocks(16);
  if(!seen0 || !seen1) $fatal(1,"old memory request not captured");
  rd=0; #80; rd=1; done_window();
  address(32'h10005678); drive=0; mem_enable=1; clocks(24);
  rd=0; #79;
  $display("latched wait/flush fast=%h stock=%h expected_new=%h",ad0,ad1,mem_data(17'h05678));
  // Characterization of an existing stock hazard, NOT a correctness pass:
  // the old response is observed after the new address flush on both paths.
  if(ad0!==ad1 || ad0!==mem_data(17'h02468))
   $fatal(1,"latched wait/flush hazard outcome changed");
  #1; rd=1; done_window(); latched_mem=0; clocks(4);
  // Starve initial prefetch, assert /RD and then permit the first response.
  // There is no PI READY signal; output correctness is checked only after
  // the delayed FIFO wait has actually resolved.
  mem_enable=0; address(32'h10002468); drive=0; clocks(16);
  rd=0; clocks(8);
  if (!dut.read_fifo_wait || !base.read_fifo_wait) $fatal(1,"FIFO wait not entered");
  mem_enable=1; clocks(16);
  if (dut.read_fifo_wait || base.read_fifo_wait) $fatal(1,"FIFO wait not cleared");
  if (ad0 !== (16'h2468 ^ 16'h95a7) || ad1 !== (16'h2468 ^ 16'h95a7))
   $fatal(1,"FIFO wait recovery fast=%h stock=%h",ad0,ad1);
  rd=1; #32;
  for(integer i=1;i<9;i=i+1) begin
   rd=0; #79;
   if(ad0 !== ((16'h2468 + 2*i) ^ 16'h95a7) || ad1 !== ((16'h2468 + 2*i) ^ 16'h95a7))
    $fatal(1,"post-wait word %0d fast=%h stock=%h",i,ad0,ad1);
   #1; rd=1; #16;
  end
  done_window();
  $display("starvation recovery and follow-up PASS");
  address(32'h1fff000c); drive=0; clocks(16);
  for(integer i=0;i<4;i=i+1) begin
   rd=0; #79;
   if(ad0 !== 16'h5aa5 || ad1 !== 16'h5aa5)
    $fatal(1,"register port mismatch fast=%h stock=%h",ad0,ad1);
   #1; rd=1; #16;
  end
  done_window();
  $display("register port PASS");
  // Resolve the first stage deterministically before each second-stage edge.
  // Check the synchronous chain and event timing, not analog metastability.
  address(32'h10003500); drive=0; clocks(16);
  if(dut.n64_pi_read_ff !== 2'b11 || base.n64_pi_read_ff !== 2'b11)
   $fatal(1,"RD synchronizer not idle");
  prev_output=o0; rd=0; @(posedge clk); #1;
  if(o0 !== prev_output) $fatal(1,"first stage affected output");
  if(dut.n64_pi_read_ff !== 2'b10 || dut.read_op !== 0 || base.read_op !== 0)
   $fatal(1,"RD first-stage isolation failed");
  @(posedge clk); #1;
  if(o0 !== prev_output) $fatal(1,"second stage affected output before clocked decode");
  if(dut.n64_pi_read_ff !== 2'b00 || dut.read_op !== 0 || base.read_op !== 0)
   $fatal(1,"RD second-stage event arrived early");
  @(posedge clk); #1;
  if(o0 !== (16'h3500 ^ 16'h95a7)) $fatal(1,"early output capture missing");
  if(dut.read_op !== 1 || base.read_op !== 1)
   $fatal(1,"RD event not registered after two stages");
  rd=1; clocks(10); done_window();
  $display("two-stage RD synchronization PASS");
  $finish;
 end
endmodule
