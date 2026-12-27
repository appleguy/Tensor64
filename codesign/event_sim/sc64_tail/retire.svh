// Simulation-only extension to tb_chip. Observe settled signals on the
// opposite edge from the list FSM. Times are rising-edge numbers at 100 MHz.
bit rt_active, rt_shared, rt_pi, rt_job;
int rt_num, rt_done, rt_req, rt_dat_on, rt_dat, rt_dma_on, rt_dma;
int rt_drain, rt_write, rt_take, rt_nwrites, rt_peak, rt_fill_at_close;
int rt_stop, rt_busy_start, rt_cmd_end, rt_card_end, rt_head, rt_stalls;
logic rt_prev_dat, rt_prev_dma, rt_prev_pending, rt_prev_take, rt_prev_command;
logic rt_prev_busy, rt_prev_card;
logic [3:0] rt_prev_state;
logic [5:0] rt_command_index;

always @(negedge clk) begin
    // Status publishes the previous head. This may coincide with the first
    // read of the next ring entry, so close the old observation first.
    if (rt_active && rt_job && dut.list_status[21:16] == rt_num+1) begin
        $display("SDTAIL,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                 card.busy_clocks, rt_shared, rt_pi, rt_num, cnt_[rt_num],
                 rt_req, rt_dat_on, rt_dat, rt_dma_on, rt_dma, rt_drain,
                 rt_take, rt_write, rt_nwrites, rt_peak, rt_fill_at_close,
                 rt_stop, rt_busy_start, rt_cmd_end, rt_card_end, rt_head, cyc, rt_stalls);
        rt_done++;
        rt_job = 0;
    end
    if (rt_active && dut.sd_list_inst.state == 1 && rt_prev_state == 0) begin
        if (rt_job) $fatal(1, "overlapping job identities");
        rt_job = 1;
        rt_num = dut.sd_list_inst.head;
        rt_req = -1;
        rt_stop = -1;
        rt_busy_start = -1;
        rt_cmd_end = -1;
        rt_card_end = -1;
        rt_dat_on = -1;
        rt_dat = -1;
        rt_dma_on = -1;
        rt_dma = -1;
        rt_drain = -1;
        rt_take = -1;
        rt_head = -1;
        rt_write = -1;
        rt_nwrites = 0;
        rt_peak = 0;
        rt_stalls = 0;
        rt_fill_at_close = -1;
    end
    if (rt_active && rt_job) begin
        if (rt_prev_command) begin
            if (!dut.sd_scb.cmd_start || dut.sd_scb.cmd_index != rt_command_index)
                $fatal(1, "sequencer command lost at MCU arbitration");
            if (rt_command_index == 12) rt_stop = cyc;
            else if (rt_command_index == (cnt_[rt_num] == 1 ? 17 : 18)) rt_req = cyc;
            else $fatal(1, "wrong list command");
        end
        if (dut.sd_scb.dat_busy && !rt_prev_dat) rt_dat_on = cyc;
        if (dut.sd_dma_scb.busy && !rt_prev_dma) rt_dma_on = cyc;
        if (rt_prev_dat && !dut.sd_scb.dat_busy) rt_dat = cyc;
        if (rt_prev_dma && !dut.sd_dma_scb.busy) rt_dma = cyc;
        if (rt_prev_pending && !dut.collect_pending) rt_drain = cyc;
        if (rt_prev_take) rt_take = cyc;
        if ({cs,ras,cas,we} == 4'b0100) begin
            rt_write = cyc;
            rt_nwrites++;
        end
        if (dut.sd_collect_inst.fill > rt_peak) rt_peak = dut.sd_collect_inst.fill;
        if (rt_fill_at_close < 0 && rt_dat > 0 && rt_dma > 0)
            rt_fill_at_close = dut.sd_collect_inst.fill;
        if (dut.sd_scb.clock_stop) rt_stalls++;
        if (rt_stop >= 0) begin
            if (!rt_prev_busy && dut.sd_scb.cmd_busy) rt_busy_start = cyc;
            if (rt_prev_busy && !dut.sd_scb.cmd_busy) rt_cmd_end = cyc;
            if (rt_prev_card && !dut.sd_scb.card_busy) rt_card_end = cyc;
        end
        if (rt_head < 0 && dut.sd_list_inst.head == rt_num+1) rt_head = cyc;
    end
    rt_prev_state = dut.sd_list_inst.state;
    rt_prev_dat = dut.sd_scb.dat_busy;
    rt_prev_dma = dut.sd_dma_scb.busy;
    rt_prev_pending = dut.collect_pending;
    rt_prev_take = dut.burst_take;
    rt_prev_busy = dut.sd_scb.cmd_busy;
    rt_prev_card = dut.sd_scb.card_busy;
    rt_prev_command = dut.seq_write && dut.seq_ready && dut.seq_reg == 5;
    rt_command_index = dut.seq_wdata[5:0];
end

// Read the same trace RAM as the guest through the PI pins. Time-only
// packets count toward the clock and capacity even though only changes print.
task read_sd_trace;
    int nrecords, changes, marks, watchdog;
    pwr(32'h1FFF_001E, 16'h6202);
    watchdog = 0;
    do begin
        prd(32'h1FFF_001C, st);
        watchdog++;
    end while (st[0] && watchdog < 8);
    pwr(32'h1FFF_001C, 16'h5400);
    if (st[15:13] != 4 || st[0] || st[12:0] < 'h800 || st[12:0] >= 'h1c00)
        $fatal(1, "incomplete, lost or full trace: %h", st);
    nrecords = (int'(st[12:0]) - 'h800) / 2;
    tsum = 0;
    changes = 0;
    marks = 0;
    for (int idx = 0; idx < nrecords; idx++) begin
        prd(32'h1FFE_1000 + idx*4, w0);
        prd(32'h1FFE_1002 + idx*4, w1);
        tsum += w0[12:0];
        case (w0[15:13])
            0: if (w1 != 0) $fatal(1, "nonempty silence event");
            4: begin
                if (w1 != 16'h6201+marks) $fatal(1, "unexpected marker %h", w1);
                marks++;
            end
            5: begin
                if (marks != 1 || w1[15:3] != 0) $fatal(1, "unframed or bad SD state");
                $display("SDRAW,%0d,%0d", tsum, w1);
                changes++;
            end
            default: $fatal(1, "unrequested event");
        endcase
    end
    if (marks != 2) $fatal(1, "missing frame");
    $display("SDTRACE,%0d,%0d,%0d", nrecords, changes, marks);
endtask

task retirement_suite;
    int jobs_n, total, mismatches, returned, before_cmd, before_stop, multi;
    bit full, pair;
    pair = $test$plusargs("PAIR");
    full = $test$plusargs("HYBRID") || pair;
    if (card.busy_clocks < 0 || card.busy_clocks > 5000) $fatal(1, "bad CARD_BUSY");
    rset(6, 0);
    rset(16, 3);
    n64_reset = 1;
    #5000;
    unlock();
    for (int i = 0; i < 65536; i++) ram.mem[i] = 16'($urandom);
    card.lat = 3000;
    card.gap = 4;
    void'($value$plusargs("CARD_LAT=%d", card.lat));
    void'($value$plusargs("CARD_GAP=%d", card.gap));
    void'($value$plusargs("CARD_NCR=%d", card.ncr));
    if (card.lat < 1 || card.lat > 100000 || card.gap < 1 || card.gap > 512)
        $fatal(1, "bad card service profile");
    if (card.ncr < 1 || card.ncr > 64) $fatal(1, "bad CARD_NCR");
    GAPNS = 450;
    void'($value$plusargs("PI_GAP=%d", GAPNS));
    jobs_n = pair ? 22 : (full ? 11 : 3);
    total = 0;
    multi = 0;
    for (int i = 0; i < jobs_n; i++) begin
        if (full) cnt_[i] = (i%11 == 0) ? 102 : (i%11 < 9) ? 256 : (i%11 == 9) ? 230 : 68;
        else cnt_[i] = (i == 0) ? 1 : (i == 1) ? 16 : 68;
        lba_[i] = 7000 + total;
        total += cnt_[i];
        if (cnt_[i] > 1) multi++;
    end
    $display("SDPLAN,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
             card.busy_clocks, card.lat, card.gap, GAPNS, jobs_n, total, card.ncr);
    for (int mode = full ? 1 : 0; mode < 3; mode++) begin
        rt_shared = mode != 0;
        rt_pi = mode == 2;
        minfill = 99;
        nread = 0;
        nbad = 0;
        rt_done = 0;
        before_cmd = card.cmds;
        before_stop = card.stops;
        arm(6);
        pw32(32'h1FFF_0050, rt_shared ? 32'h5353 : 32'h5351);
        pwr(32'h1FFF_001C, 16'h5409);
        pwr(32'h1FFF_001E, 16'h6201);
        rt_active = 1;
        jobs(32'h0200_0000, jobs_n);
        while (dut.sd_list_inst.head != jobs_n && !dut.sd_list_inst.error) begin
            if (rt_pi) fburst(32'h1000_0000, 2560, 27.83, 40, 0);
            else #100;
        end
        #100;
        prd32(32'h1FFF_0050, ls);
        rt_active = 0;
        read_sd_trace();
        mismatches = lbad(27'h200_0000, jobs_n);
        returned = card.cmds - before_cmd;
        $display("SDCHECK,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                 rt_shared, rt_pi, rt_done, mismatches, nread, nbad, minfill, returned,
                 card.stops-before_stop, ram.viol, ls);
        if (!ls[31] || ls[30] || ls[15] || ls[21:16] != jobs_n || ls[5:0] != jobs_n ||
            rt_done != jobs_n || mismatches || nbad || returned != jobs_n + multi ||
            card.stops-before_stop != multi || card.illegal || card.crcerr || ram.viol ||
            dut.collect_pending || dut.sd_dma_scb.busy || dut.sd_scb.dat_busy)
            $fatal(1, "retirement case did not drain cleanly");
        pw32(32'h1FFF_0050, 0);
        arm(0);
    end
    if (fails) $fatal(1, "chip startup failed");
    $display("SDTAIL_DONE,%0d,%0d", jobs_n, cyc);
endtask
