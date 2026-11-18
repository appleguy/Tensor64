`timescale 1ns/1ps
module pi_profiler_paired_read_tb #(parameter integer PHASE_NS=0);
 reg clk=0; always #5 clk=~clk;
 reg reset=1, nreset=0, nmi=1, alel=0, aleh=1, rd=1, wr=1, drive=0;
 reg [15:0] val=0;
 tri [15:0] ad;
 wire oe;
 wire [15:0] out;
 assign ad = oe ? out : 16'hzzzz;
 assign ad = drive ? val : 16'hzzzz;
 mem_bus m();
 n64_reg_bus r();
 n64_scb s();
 assign m.ack = m.request;
 assign m.rdata = 16'h95a7;
 assign r.cfg_rdata = 16'h5aa5;
 assign r.dd_rdata = 16'h5aa5;
 assign r.flashram_rdata = 16'h5aa5;

 n64_pi dut(.clk(clk),.reset(reset),.mem_bus(m),.reg_bus(r),.n64_scb(s),
            .n64_reset(nreset),.n64_nmi(nmi),.n64_pi_alel(alel),.n64_pi_aleh(aleh),
            .n64_pi_read(rd),.n64_pi_write(wr),.n64_pi_ad_in(ad),.n64_pi_ad_oe_o(oe),.n64_pi_ad_out_o(out));
 task clocks(input integer n); repeat(n) @(negedge clk); if(PHASE_NS) #PHASE_NS; endtask
 task address(input [31:0] a); begin
   drive=1; val=a[31:16]; aleh=1; alel=1; clocks(8);
   val=a[15:0]; aleh=0; alel=1; clocks(8);
   aleh=0; alel=0; clocks(8);
 end endtask
 task finish_window; begin
   rd=1; wr=1; aleh=1; alel=0; drive=0; clocks(20);
 end endtask
 task read_half(input integer low, high, output reg [15:0] data); begin
   rd=0; clocks(low); data=ad; rd=1; clocks(high);
 end endtask
 task write_half(input [15:0] data); begin
   val=data; drive=1; wr=0; clocks(8); wr=1; clocks(8);
 end endtask
 task write_control(input [15:0] upper, lower); begin
   address(32'h1fff0100); write_half(upper); write_half(lower); finish_window();
 end endtask
 task read_word(input [31:0] addr, input integer low, high, output reg [31:0] pair); begin
   address(addr); drive=0;
   read_half(low, high, pair[31:16]); read_half(low, high, pair[15:0]); finish_window();
 end endtask
 task assert_word(input [31:0] addr, want, input integer low, high); reg [31:0] pair; begin
   read_word(addr,low,high,pair);
   if(pair!==want) $fatal(1,"PI pair addr=%h low=%0d high=%0d got=%h expected=%h",addr,low,high,pair,want);
 end endtask

 reg [15:0] data;
 integer i, low, high, checked_pairs=0;
 initial begin
   s.bootloader_enabled=0; s.rom_write_enabled=0; s.rom_shadow_enabled=0;
   s.rom_extended_enabled=0; s.sram_enabled=0; s.sram_banked=0;
   s.flashram_enabled=0; s.dd_enabled=0; s.ddipl_enabled=0;
   s.flashram_read_mode=0; s.cfg_unlock=1;
   clocks(8); reset=0; nreset=1; clocks(16);
   assert_word(32'h1fff000c,32'h5aa55aa5,8,8); checked_pairs=checked_pairs+1;
   // 128 deliberately separated ROM transactions, each with 2 physical
   // strobes, fills 4 slots and loses 124 without forcing internal state.
   write_control(16'h0001,16'h0000);
   for(i=0;i<128;i=i+1) begin
     address(32'h10001234); drive=0; clocks(12);
     read_half(8,8,data); if(data!==16'h95a7) $fatal(1,"stock ROM first read got=%h",data);
     read_half(8,8,data); if(data!==16'h95a7) $fatal(1,"stock ROM second read got=%h",data);
     finish_window();
   end
   write_control(16'h0002,16'h000c); // disarm and select word 12 (start addr low)
   clocks(20);
   for(low=5;low<=12;low=low+1) begin
     for(high=5;high<=12;high=high+1) begin
       assert_word(32'h1fff0104,32'h12340004,low,high); // data low address sentinel / records
       assert_word(32'h1fff0108,32'h007c0000,low,high); // loss low / high
       checked_pairs=checked_pairs+2;
     end
   end
   // Re-read after selecting byte count instead of start address.
   write_control(0,16'd14); clocks(20);
   assert_word(32'h1fff0104,32'h00040004,8,8); checked_pairs=checked_pairs+1;
   s.cfg_unlock=0; clocks(8);
   // Locked CONFIG region must not be served.
   assert_word(32'h1fff000c,32'hzzzzzzzz,8,8); checked_pairs=checked_pairs+1;
   assert_word(32'h1fff0104,32'hzzzzzzzz,8,8); checked_pairs=checked_pairs+1;
   $display("paired profiler MMIO PASS words=%0d records=4 loss=124",checked_pairs);
   $finish;
 end
endmodule
