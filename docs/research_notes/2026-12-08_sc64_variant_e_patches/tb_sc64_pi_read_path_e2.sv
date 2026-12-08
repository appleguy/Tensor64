`timescale 1ns/1ps
// E2 equivalence check: the early-output assignment moved into the FIFO
// controller process (single driver for dq_out and ad_out) must produce the
// same ad_out waveform as variant E's separate-process version, on the same
// stimuli as tb_sc64_pi_read_path.sv.
module tb_sc64_pi_read_path_e2;
  logic clk=0;
  always #5 clk=~clk;
  logic reset=1, flush=0, read_op=0, reg_read=0;
  logic [15:0] reg_rdata=16'h0;
  logic fifo_write=0;
  logic [15:0] fifo_wdata=16'h0;
  wire fifo_empty, fifo_full;
  logic fifo_read=0, fifo_wait=0;
  wire [15:0] fifo_rdata;
  logic [15:0] dq_out=0, out_baseline=0, out_early=0, out_e2=0;
  integer word_count=0;
  logic [15:0] words[0:3];

  n64_pi_fifo fifo(.clk(clk), .reset(reset), .flush(flush),
    .full(fifo_full), .write(fifo_write), .wdata(fifo_wdata),
    .empty(fifo_empty), .read(fifo_read), .rdata(fifo_rdata));

  // Variant E: separate-process assignment (as published in the patch).
  always @(posedge clk) begin
    if (reset) begin
      fifo_read <= 0; fifo_wait <= 0; dq_out <= 0;
    end else begin
      fifo_read <= 0;
      if (flush) fifo_wait <= 0;
      if (!reg_read) begin
        if (read_op) begin
          if (fifo_empty) fifo_wait <= 1;
          else begin fifo_read <= 1; dq_out <= fifo_rdata; end
        end
        if (!fifo_empty && fifo_wait) begin
          fifo_read <= 1; fifo_wait <= 0; dq_out <= fifo_rdata;
        end
      end else if (read_op) dq_out <= reg_rdata;
    end
  end
  always @(posedge clk) begin
    out_baseline <= dq_out;
    if (!reg_read && ((read_op && !fifo_empty) || (fifo_wait && !fifo_empty)))
      out_early <= fifo_rdata;
    else if (reg_read && read_op)
      out_early <= reg_rdata;
    else
      out_early <= dq_out;
  end

  // Variant E2: merged single-process assignment (dq_out + ad_out together).
  always @(posedge clk) begin
    if (reset) begin
      out_e2 <= 0;
    end else begin
      out_e2 <= dq_out;
      if (!reg_read) begin
        if (read_op) begin
          if (fifo_empty) begin end
          else out_e2 <= fifo_rdata;
        end
        if (!fifo_empty && fifo_wait) out_e2 <= fifo_rdata;
      end else if (read_op) out_e2 <= reg_rdata;
    end
  end

  // Any cycle where E and E2 disagree is a bug.
  always @(posedge clk) begin
    if (!reset) begin
      #1;
      if (out_e2 !== out_early)
        $fatal(1, "E2/E mismatch: e2=%h e=%h", out_e2, out_early);
    end
  end

  task automatic tick; begin @(posedge clk); #1; end endtask
  task automatic load_word(input [15:0] w);
    begin
      @(negedge clk); fifo_wdata = w; fifo_write=1; tick();
      @(negedge clk); fifo_write=0;
    end
  endtask
  task automatic expect_word(input [15:0] expected, input integer idx);
    begin
      @(negedge clk); read_op=1; tick();
      if (out_e2 !== expected) $fatal(1,"e2 word[%0d]: got %h want %h", idx,out_e2,expected);
      @(negedge clk); read_op=0; tick();
      if (out_e2 !== expected) $fatal(1,"e2 settle word[%0d]",idx);
      repeat(3) tick();
      word_count++;
    end
  endtask
  integer i;
  initial begin
    words[0]=16'h1345; words[1]=16'h872a; words[2]=16'hc0de; words[3]=16'h4af1;
    repeat(3) tick();
    @(negedge clk); reset=0;
    for(i=0;i<4;i++) load_word(words[i]);
    for(i=0;i<4;i++) expect_word(words[i],i);
    if (!fifo_empty) $fatal(1,"four FIFO words not drained");
    // empty-FIFO read must not emit stale data in E2
    @(negedge clk); read_op=1; tick();
    if(out_e2!==words[3]) $fatal(1,"e2 changed on empty FIFO");
    @(negedge clk); read_op=0; tick();
    if(!fifo_wait) $fatal(1,"missed empty-FIFO wait");
    load_word(16'hfeed); tick();
    if(out_e2!==16'hfeed) $fatal(1,"e2 no stall resolve");
    tick(); repeat(1) tick();
    if(!fifo_empty) $fatal(1,"e2 stall did not pop");
    // register read bypass
    @(negedge clk); reg_read=1; reg_rdata=16'h47b9; read_op=1; tick();
    if(out_e2!==16'h47b9) $fatal(1,"e2 reg read");
    @(negedge clk); read_op=0; tick();
    $display("PASS E2-EQUIV: %0d words, E2==E every cycle, stall+register paths covered",word_count);
    $finish;
  end
endmodule
