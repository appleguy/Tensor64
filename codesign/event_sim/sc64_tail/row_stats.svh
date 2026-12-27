// Counter-only observation at the behavioral SDRAM pins. No input to the DUT.
// Count actual commands, avoiding inference from overlapping software spans.
int row_cart;
int row_act, row_pre, row_pr1, row_rd, row_wr, row_ref, row_visits, row_under_pi;
int row_rx_peak, row_pi_stalls, row_last, row_period, row_start;
int row_seq_reads, row_seq_writes;
bit row_prev_write;

always @(negedge clk) begin
    if (rt_active) begin
        if (row_start == 0) row_start = cyc;
        if (dut.sd_top_inst.sd_dat_inst.fifo_8kb_rx_inst.fifo_8kb_lattice_generated_inst.n > row_rx_peak)
            row_rx_peak = dut.sd_top_inst.sd_dat_inst.fifo_8kb_rx_inst.fifo_8kb_lattice_generated_inst.n;
        if (dut.sd_scb.clock_stop) row_pi_stalls++;
        case ({cs,ras,cas,we})
            4'b0011: begin
                row_act++;
                if (cyc - row_last < 2) $fatal(1, "back-to-back ACT");
                row_last = cyc;
                if ({ba,a} >= row_cart/2048 && {ba,a} < (row_cart+2*MX_STRIDE+GW_BYTES+2047)/2048)
                    row_seq_writes++;
                else row_seq_reads++;
            end
            4'b0010: if (a[10]) row_pre++; else row_pr1++;
            4'b0001: row_ref++;
            4'b0101: row_rd++;
            4'b0100: begin
                row_wr++;
                if (!row_prev_write) row_visits++;
                if (dut.n64_scb.pi_sdram_active) row_under_pi++;
            end
            default: ;
        endcase
        row_prev_write = ({cs,ras,cas,we} == 4'b0100);
    end
end

task row_report;
    row_period = cyc - row_start;
    $display("ROW_STATS,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
        row_cart, $test$plusargs("PARK"), $test$plusargs("GROUP32"), row_period, row_act, row_seq_reads,
        row_seq_writes, row_pre, row_pr1, row_ref, row_rd, row_wr, row_visits, row_under_pi,
        row_rx_peak, row_pi_stalls, minfill);
    if (row_wr != 3*GW_BYTES/2 || row_visits*($test$plusargs("GROUP32") ? 16 : 8) != row_wr)
        $fatal(1, "wrong count of SD writes or visits");
endtask
