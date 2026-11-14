// Experimental passive PI observer. Four raw records or one lossless
// capture-wide summary (arm bit 2); NO FLASH until timing closed.
module n64_profiler (
 input wire clk, reset,
 input wire start_window, end_window, strobe_read, strobe_write,
 input wire fifo_wait, fifo_failure,
 input wire [31:0] start_address,
 input wire mmio_write, input wire [5:0] mmio_addr, mmio_write_addr, input wire [15:0] mmio_wdata,
 output reg [15:0] mmio_rdata
);
 reg [15:0] ram [0:63] /* synthesis syn_ramstyle = "distributed" */;
 reg [10:0] rd_index;
 reg [15:0] rd_data;
 reg [63:0] tick, first_tick, last_tick, first_loss, last_loss, sync_tick;
 reg [31:0] addr, byte_count, seq, loss, wait_total, failure_total;
 reg [15:0] sync_id;
 reg [7:0] records;
 reg armed, active, seen, is_write, wait_flag, fail_flag, sync_valid;
 reg summary_mode, summary_seen;
 reg busy, capture; reg [3:0] serial_word; reg [31:0] capture_seq;
 reg [15:0] serial_data;
 wire strobe = strobe_read | strobe_write;
 wire effective_seen = seen | (active && strobe);
 wire [31:0] final_bytes = byte_count + ((active && strobe) ? 32'd2 : 32'd0);
 wire [63:0] final_first = seen ? first_tick : tick;
 wire [63:0] final_last = (active && strobe) ? tick : last_tick;
 wire final_wait = wait_flag | (active && strobe && fifo_wait);
 wire final_fail = fail_flag | (active && strobe && fifo_failure);
 wire final_write = seen ? is_write : strobe_write;
 // The 16-word host record layout is unchanged. A captured window keeps
 // the capture registers stable until the last word has been serialized.
 always @* begin
  case(serial_word)
   4'd0: serial_data={4'd0,fail_flag,wait_flag,is_write,1'b0,(summary_mode ? 8'd2 : 8'd1)};
   4'd1: serial_data=16'd0;
   4'd2: serial_data=capture_seq[15:0];
   4'd3: serial_data=capture_seq[31:16];
   4'd4: serial_data=first_tick[15:0];
   4'd5: serial_data=first_tick[31:16];
   4'd6: serial_data=first_tick[47:32];
   4'd7: serial_data=first_tick[63:48];
   4'd8: serial_data=last_tick[15:0];
   4'd9: serial_data=last_tick[31:16];
   4'd10: serial_data=last_tick[47:32];
   4'd11: serial_data=last_tick[63:48];
   4'd12: serial_data=addr[15:0];
   4'd13: serial_data=addr[31:16];
   4'd14: serial_data=byte_count[15:0];
   4'd15: serial_data=byte_count[31:16];
  endcase
 end
 always @(posedge clk) begin
  rd_data <= rd_index[10:6] == 0 ? ram[rd_index[5:0]] : 16'd0;
  if (busy) ram[{records[1:0],serial_word}] <= serial_data;
 end
 always @* begin
  mmio_rdata=16'd0;
  case(mmio_addr)
   6'h00: mmio_rdata={11'd0,sync_valid,active,busy,armed,1'b0};
   6'h02: mmio_rdata={5'd0,rd_index};
   6'h04: mmio_rdata=rd_data;
   6'h06: mmio_rdata={8'd0,records};
   6'h08: mmio_rdata=loss[15:0]; 6'h0a: mmio_rdata=loss[31:16];
   6'h0c: mmio_rdata=wait_total[15:0]; 6'h0e: mmio_rdata=wait_total[31:16];
   6'h10: mmio_rdata=failure_total[15:0]; 6'h12: mmio_rdata=failure_total[31:16];
   6'h14: mmio_rdata=sync_id;
   6'h16: mmio_rdata=sync_tick[15:0]; 6'h18: mmio_rdata=sync_tick[31:16];
   6'h1a: mmio_rdata=sync_tick[47:32]; 6'h1c: mmio_rdata=sync_tick[63:48];
   6'h20: mmio_rdata=first_loss[15:0]; 6'h22: mmio_rdata=first_loss[31:16];
   6'h24: mmio_rdata=first_loss[47:32]; 6'h26: mmio_rdata=first_loss[63:48];
   6'h28: mmio_rdata=last_loss[15:0]; 6'h2a: mmio_rdata=last_loss[31:16];
   6'h2c: mmio_rdata=last_loss[47:32]; 6'h2e: mmio_rdata=last_loss[63:48];
   default: mmio_rdata=0;
  endcase
 end
 always @(posedge clk) begin
  if (reset) begin
   tick<=0; first_tick<=0; last_tick<=0; first_loss<=0; last_loss<=0; sync_tick<=0;
   addr<=0; byte_count<=0; seq<=0; loss<=0; wait_total<=0; failure_total<=0;
   sync_id<=0; sync_valid<=0; records<=0; armed<=0; active<=0; seen<=0;
   is_write<=0; wait_flag<=0; fail_flag<=0; busy<=0; capture<=0; capture_seq<=0; serial_word<=0; rd_index<=0;
   summary_mode<=0; summary_seen<=0;
  end else begin
   tick<=tick+1'b1;
   if (busy) begin
    if (serial_word==15) begin busy<=0; serial_word<=0; records<=records+1'b1; end
    else serial_word<=serial_word+1'b1;
   end
   if (mmio_write && mmio_write_addr==6'h02) rd_index<=mmio_wdata[10:0];
   if (mmio_write && mmio_write_addr==6'h14 && !active && !start_window) begin
    sync_tick<=tick; sync_id<=mmio_wdata; sync_valid<=1;
   end
   if (mmio_write && mmio_write_addr==6'h00 && mmio_wdata[0] && !busy && !active) begin
    armed<=1; seen<=0; records<=0; seq<=0; loss<=0; first_loss<=0; last_loss<=0;
    wait_total<=0; failure_total<=0; sync_valid<=0;
    summary_mode<=mmio_wdata[2]; summary_seen<=0;
    first_tick<=0; last_tick<=0; addr<=0; byte_count<=0;
    is_write<=0; wait_flag<=0; fail_flag<=0;
   end else begin
    if (mmio_write && mmio_write_addr==6'h00 && mmio_wdata[1]) begin
     armed<=0;
     // In summary mode the final record is serialized only after the host
     // disarms a *completed* burst: no 16-cycle blind spot during PI traffic.
     if (armed && summary_mode && !active && !busy && seq!=0) begin
      capture_seq<=seq; busy<=1; serial_word<=0;
     end
    end
    if (armed && start_window) begin
     active<=1; seen<=0;
     capture<=!summary_mode && !busy && (records<4);
     if (summary_mode) begin
      // Preserve the first window's start address; ignore empty windows.
      if (!summary_seen) addr<=start_address;
     end else if (!busy && records<4) begin
      addr<=start_address; byte_count<=0; wait_flag<=0; fail_flag<=0;
     end
    end
    if (armed && active && strobe) begin
     seen<=1;
     if (summary_mode) begin
      // Count every 16-bit PI strobe and retain the entire capture span.
      // These fields cannot be serialized until disarm; no shared-register
      // overwrite is possible while PI windows are in flight.
      if (!summary_seen) begin first_tick<=tick; is_write<=strobe_write; end
      summary_seen<=1;
      last_tick<=tick; byte_count<=byte_count+2;
      if (fifo_wait) wait_flag<=1;
      if (fifo_failure) fail_flag<=1;
     end else if (capture) begin
      if (!seen) begin first_tick<=tick; is_write<=strobe_write; end
      last_tick<=tick; byte_count<=byte_count+2;
      if (fifo_wait) wait_flag<=1;
      if (fifo_failure) fail_flag<=1;
     end
     if (fifo_wait && wait_total!=32'hffffffff) wait_total<=wait_total+1'b1;
     if (fifo_failure && failure_total!=32'hffffffff) failure_total<=failure_total+1'b1;
    end
    if (armed && end_window && active) begin
     active<=0;
     if (effective_seen) begin
      seq<=seq+1'b1;
      if (summary_mode) begin
       // seq is the exact number of PI windows with any strobe; the final
       // summary record uses it as window_count rather than a sequence ID.
      end else if (capture) begin
       // Freeze the original event registers rather than duplicating them
       // in a 256-bit staging shift register.
       byte_count<=final_bytes; first_tick<=final_first; last_tick<=final_last;
       wait_flag<=final_wait; fail_flag<=final_fail; is_write<=final_write;
       capture_seq<=seq; busy<=1; serial_word<=0;
      end else begin
       if (loss==0) first_loss<=tick;
       last_loss<=tick;
       if (loss!=32'hffffffff) loss<=loss+1'b1;
      end
     end
    end
   end
  end
 end
endmodule
