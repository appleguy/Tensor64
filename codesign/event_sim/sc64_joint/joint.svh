// Passive counters and PI master for the existing Image C chip fixture.
// The counter origin is the returned TAIL write. The common fixed slice
// excludes list startup, the inter-command gap and both stream tails.
localparam int J_LO = 65536, J_HI = 524288, J_TOTAL = 655360;
int j_origin, j_dst, j_len, j_mode, j_phase;
bit j_live, j_prev_wr;
int j_first_rx, j_last_rx, j_first_wr, j_last_wr, j_rx, j_wr, j_head;
int j_rx_max, j_fill_max, j_full, j_block, j_stopped, j_pending, j_longest, j_delay;
int j_ref, j_act, j_pre, j_rd, j_visits, j_under_pi, j_mapped_bad;
int j_demand, j_guard, j_low, j_edge, j_mem, j_other, j_grant;
int j_pi_words, j_rx_bytes, j_sd_words, j_slice, j_samples, j_empty, j_bad_oe, j_min = 99;
int j_first_sample, j_first_error = -1, j_skew;
real j_launch, j_first_ns, j_pi_span;
int j_pi_start, j_pi_end;
int j_half_tail [0:1], j_half_end [0:1], j_half_rx [0:1], j_half_debt [0:1];
// 17 adjacent 65536-cycle bins, then the remaining drain to HEAD2.
int j_arrived[0:17], j_committed[0:17], j_sampled[0:17], j_peak[0:17], j_final[0:17];
int j_window_block[0:17], j_window_stop[0:17], j_max_debt, j_first_peak;
wire [4:0] j_fill = dut.sd_collect_inst.fill;
wire [4:0] j_available = dut.n64_top_inst.n64_pi_inst.fast_wptr -
                         dut.n64_top_inst.n64_pi_inst.fast_rptr;
wire [10:0] j_rx_level = dut.sd_top_inst.sd_dat_inst.fifo_8kb_rx_inst.fifo_8kb_lattice_generated_inst.n;
wire [9:0] j_rc = dut.memory_sdram_inst.refresh_counter[9:0];
wire j_ref_guard = j_rc[9] && j_rc[7] && j_rc[6];
wire j_pi = dut.n64_scb.pi_sdram_active;
wire j_burst = dut.memory_sdram_inst.in_burst;
wire j_waiting = dut.burst_request && !j_burst;

task automatic joint_sample(input int i);
    if (j_live) begin
        j_samples++;
        if (cyc - j_origin < 17*65536) j_sampled[(cyc-j_origin)/65536] += 2;
        if (cyc-j_origin >= J_LO && cyc-j_origin < J_HI) j_pi_words++;
        if (j_samples == 1) begin
            j_first_sample = cyc - j_origin;
            j_first_ns = $realtime - j_launch;
        end
        if (j_available < j_min) j_min = j_available;
        if (!j_available) j_empty++;
        if (!dut.n64_top_inst.n64_pi_inst.ad_oe_mux) j_bad_oe++;
        if (ad !== want_ && j_first_error < 0) j_first_error = j_samples - 1;
    end
endtask

// Same edge and address as the existing SDRAM model's actual memory update.
// rx_write goes high on the edge that assembles a complete payload byte.
always @(negedge clk) if (j_live) begin
    int t, at, bin_id, debt;
    bit writing, inside_slice;
    t = cyc - j_origin;
    bin_id = t >= 17*65536 ? 17 : t/65536;
    inside_slice = t >= J_LO && t < J_HI;
    if (inside_slice) j_slice++;
    writing = {cs,ras,cas,we} == 4'b0100;
    if (dut.sd_top_inst.sd_dat_inst.rx_write) begin
        if (j_rx == 0) j_first_rx = t;
        j_last_rx = t;
        j_rx++;
        j_arrived[bin_id]++;
        if (inside_slice) j_rx_bytes++;
        if (j_rx % 131072 == 0) begin
            at = j_rx/131072 - 1;
            j_half_rx[at] = t;
            j_half_debt[at] = j_rx - 2*(j_wr + writing);
        end
    end
    if (j_rx_level > j_rx_max) j_rx_max = j_rx_level;
    if (j_fill > j_fill_max) j_fill_max = j_fill;
    if (j_fill == 16) begin
        j_full++;
        if (dut.sd_dma_mem_bus.request && !dut.sd_collect_inst.collect_ack) begin
            j_block++;
            j_window_block[bin_id]++;
        end
    end
    if (dut.sd_scb.clock_stop) begin
        j_stopped++;
        j_window_stop[bin_id]++;
    end
    if (dut.collect_pending) j_pending++;
    // Partition every queued, not-yet-in-burst request cycle. Priorities
    // below label simultaneous conditions once, not additive lost bandwidth.
    if (j_waiting) begin
        j_demand++;
        j_delay++;
        if (j_delay > j_longest) j_longest = j_delay;
        if (dut.memory_sdram_inst.next_state == 4'd8) j_grant++;
        else if (j_ref_guard || dut.memory_sdram_inst.pending_refresh) j_guard++;
        else if (!dut.burst_ok) begin
            if (&dut.n64_mem_bus.address[10:6]) j_edge++;
            else j_low++;
        end else if (dut.sdram_mem_bus.request) j_mem++;
        else j_other++;
    end else j_delay = 0;
    case ({cs,ras,cas,we})
        4'b0001: j_ref++;
        4'b0011: j_act++;
        4'b0010: j_pre++;
        4'b0101: j_rd++;
        4'b0100: begin
            if (ram.x != (j_dst/2+j_wr) || dqm != 0) j_mapped_bad++;
            if (j_wr == 0) j_first_wr = t;
            if (!j_prev_wr) j_visits++;
            if (j_pi) j_under_pi++;
            if (inside_slice) j_sd_words++;
            j_last_wr = t;
            j_wr++;
            j_committed[bin_id] += 2;
            if (j_wr % 65536 == 0) begin
                at = j_wr/65536 - 1;
                j_half_end[at] = t;
                j_half_tail[at] = t - j_half_rx[at];
            end
        end
        default: ;
    endcase
    debt = j_rx - 2*j_wr;
    if (debt < 0) $fatal(1, "SDRAM write without a payload");
    if (debt > j_max_debt) begin j_max_debt = debt; j_first_peak = t; end
    if (debt > j_peak[bin_id]) j_peak[bin_id] = debt;
    j_final[bin_id] = debt;
    j_prev_wr = writing;
    if (dut.sd_list_inst.head == 2 && !j_head) j_head = t;
end

task joint_suite;
    int bad, page;
    bit with_pi, with_sd;
    j_dst = 32'h0200_0000;
    j_len = 65536;
    j_mode = 3;
    j_phase = 0;
    void'($value$plusargs("MODE=%d", j_mode));
    void'($value$plusargs("LENGTH=%d", j_len));
    void'($value$plusargs("DEST=%h", j_dst));
    void'($value$plusargs("PHASE=%d", j_phase));
    void'($value$plusargs("SKEW=%d", j_skew));
    if (j_mode < 1 || j_mode > 3 || !(j_len inside {65536,5120,4096,512}) ||
        j_skew < 0 || j_skew > 10000 ||
        j_dst < 131072 || j_dst > 'h3fc0000 || j_dst%512 || j_phase < 0 || j_phase > 780)
        $fatal(1, "bad joint pin parameters");
    with_pi = j_mode[0];
    with_sd = j_mode[1];
    card.lat = 17508;
    card.gap = 4;
    card.ncr = 5;
    GAPNS = 450;
    rset(6, 0);
    rset(16, 3);
    n64_reset = 1;
    #5000;
    unlock();
    for (int i = 0; i < 65536; i++) ram.mem[i] = 16'($urandom);
    arm(6);
    pw32(32'h1FFF_0050, 32'h5353);
    for (int i = 0; i < 2; i++) begin
        cnt_[i] = 256;
        lba_[i] = 7000 + 256*i;
        job(i, j_dst + 131072*i);
    end
    if (j_phase) #(j_phase*10);
    pw32(32'h1FFF_0054, with_sd ? 2 : 0);
    j_origin = cyc;
    j_live = 1;
    if (with_pi) begin
        if (j_skew) #(j_skew*10);
        j_pi_start = cyc;
        j_launch = $realtime;
        for (int k = 0; k < J_TOTAL/j_len; k++) begin
            page = (k % (131072/j_len))*j_len;
            fburst(32'h1000_0000 + page, j_len/2, 27.83, 40, 0);
        end
        j_pi_end = cyc;
        j_pi_span = $realtime - j_launch;
    end
    if (with_sd) begin
        while (dut.sd_list_inst.head != 2 && !dut.sd_list_inst.error) #100;
        #100;
    end
    j_live = 0;
    bad = with_sd ? lbad(j_dst, 2) : 0;
    $display("DEBT,peak=%0d,at=%0d,final=%0d,skew=%0d", j_max_debt,j_first_peak,j_rx-2*j_wr,j_skew);
    for (int w = 0; w < 17; w++)
        $display("BIN,id=%0d,pi=%0d,rx=%0d,commit=%0d,peak=%0d,ending=%0d,block=%0d,stop=%0d",
            w,j_sampled[w],j_arrived[w],j_committed[w],j_peak[w],j_final[w],j_window_block[w],j_window_stop[w]);
    $display("CONFIG,mode=%0d,length=%0d,dest=%0d,phase=%0d,lo=%0d,hi=%0d,group32=%0d,park=%0d",
             j_mode,j_len,j_dst,j_phase,J_LO,J_HI,$test$plusargs("GROUP32"),$test$plusargs("PARK"));
    $display("SLICE,ticks=%0d,pi_bytes=%0d,sd_bytes=%0d,rx_bytes=%0d", j_slice,2*j_pi_words,2*j_sd_words,j_rx_bytes);
    $display("PI,ticks=%0d,span_ps=%0d,first_ps=%0d,first_tick=%0d,words=%0d,bad=%0d,missing_oe=%0d,empty=%0d,first_error=%0d,min_available=%0d,min_sync=%0d",
             j_pi_end-j_pi_start,longint'(j_pi_span*1000),longint'(j_first_ns*1000),j_first_sample,j_samples,nbad,j_bad_oe,j_empty,j_first_error,j_min,minfill);
    $display("SD,rx=%0d,writes=%0d,first_rx=%0d,last_rx=%0d,first_write=%0d,last_write=%0d,head=%0d,rx_peak=%0d,collector_peak=%0d,full=%0d,blocked=%0d,stop=%0d,pending=%0d",
             j_rx,j_wr,j_first_rx,j_last_rx,j_first_wr,j_last_wr,j_head,j_rx_max,j_fill_max,j_full,j_block,j_stopped,j_pending);
    $display("TAIL,rx0=%0d,commit0=%0d,tail0=%0d,debt0=%0d,rx1=%0d,commit1=%0d,tail1=%0d,debt1=%0d",
             j_half_rx[0],j_half_end[0],j_half_tail[0],j_half_debt[0],j_half_rx[1],j_half_end[1],j_half_tail[1],j_half_debt[1]);
    $display("WAIT,demand=%0d,grant=%0d,refresh=%0d,pi_guard=%0d,row=%0d,memory=%0d,other=%0d,longest=%0d",
             j_demand,j_grant,j_guard,j_low,j_edge,j_mem,j_other,j_longest);
    $display("PINS,refresh=%0d,act=%0d,pre=%0d,read=%0d,visits=%0d,under_pi=%0d,addr_bad=%0d,sd_bad=%0d,violations=%0d",
             j_ref,j_act,j_pre,j_rd,j_visits,j_under_pi,j_mapped_bad,bad,ram.viol);
    if (fails || ram.viol || j_mapped_bad || bad || j_slice != J_HI-J_LO ||
        j_samples != (with_pi ? J_TOTAL/2 : 0) || nbad || j_bad_oe || j_empty ||
        j_rx != (with_sd ? 262144 : 0) || j_wr*2 != j_rx ||
        card.stops != (with_sd ? 2 : 0) || card.illegal || card.crcerr ||
        dut.sd_list_inst.error || dut.collect_pending || dut.sd_dma_scb.busy || dut.sd_scb.dat_busy)
        $fatal(1,"joint data mismatch");
    $display("JOINT_OK");
endtask
