// Variable Image C traffic. The driver sees the two PI status halfwords.
// Internal monitors never release work. Every timestamp is a 100 MHz tick.
localparam int RP_MAX = 1024;
int rp_base[0:63], rp_first[0:63], rp_end[0:63], rp_rx[0:63], rp_ack[0:63];
int rp_post[0:63], rp_visible[0:63], rp_poll_begin[0:63];
int rp_addr[0:RP_MAX-1], rp_bytes[0:RP_MAX-1], rp_need[0:RP_MAX-1];
int rp_src[0:RP_MAX-1], rp_delay[0:RP_MAX-1];
int rp_n, rp_count, rp_slot, rp_origin, rp_seen, rp_polls, rp_last_hw;
int rp_rx_first[0:63];
int rp_tx, rp_byte, rp_ac_job, rp_ac_byte, rp_rx_job, rp_rx_byte;
int rp_early, rp_badaddr, rp_visits, rp_streak, rp_under, rp_badgroup;
int rp_oe, rp_underflow, rp_wrong, rp_first_bad = -1, rp_first_tick, rp_floor;
int rp_block, rp_full, rp_refresh, rp_read, rp_stopped, rp_poll_pause;
bit rp_live, rp_in;
int rp_ring_origin = 0;
wire [5:0] rp_rel_head = dut.sd_list_inst.head - rp_ring_origin[5:0];
int rp_dq_bad;

function automatic [15:0] rp_pattern(input int source);
    // Source offsets are byte addresses in a synthetic card. All read pieces
    // and DRAM payload addresses are even, so neither byte straddles a sector.
    return {card.data(source>>9, source & 511), card.data(source>>9, (source & 511)+1)};
endfunction

task automatic rp_sample(input int i);
    if (rp_in) begin
        if (i == 0) rp_first_tick = cyc-rp_origin;
        if (j_available < rp_floor) rp_floor = j_available;
        if (!j_available) rp_underflow++;
        if (!dut.n64_top_inst.n64_pi_inst.ad_oe_mux) rp_oe++;
        if (ad !== rp_pattern(rp_src[rp_slot] + 2*i)) begin
            if (rp_first_bad < 0) rp_first_bad = i;
            rp_wrong++;
        end
    end
endtask

always @(posedge clk) if (rp_live && dut.sd_dma_mem_bus.request &&
        dut.sd_dma_mem_bus.write && dut.sd_dma_mem_bus.ack) begin
    rp_ac_byte += 2;
    if (rp_ac_byte == cnt_[rp_ac_job]*512) begin
        rp_ack[rp_ac_job] = cyc - rp_origin;
        rp_ac_job++;
        rp_ac_byte = 0;
    end
end

always @(negedge clk) if (rp_live) begin
    int t;
    t = cyc-rp_origin;
    if (dut.sd_top_inst.sd_dat_inst.rx_write) begin
        if (!rp_rx_byte) rp_rx_first[rp_rx_job] = t;
        rp_rx_byte++;
        if (rp_rx_byte == cnt_[rp_rx_job]*512) begin
            rp_rx[rp_rx_job] = t;
            rp_rx_job++;
            rp_rx_byte = 0;
        end
    end
    if (j_fill == 16) begin
        rp_full++;
        if (dut.sd_dma_mem_bus.request && !dut.sd_collect_inst.collect_ack) rp_block++;
    end
    if (dut.sd_scb.clock_stop) rp_stopped++;
    if ({cs,ras,cas,we} == 4'b0001) rp_refresh++;
    if ({cs,ras,cas,we} == 4'b0101) rp_read++;
    if ({cs,ras,cas,we} == 4'b0100) begin
        if (rp_tx >= rp_n || ram.x != (rp_base[rp_tx]+rp_byte)/2 || dqm != 0)
            rp_badaddr++;
        if (dq !== rp_pattern(lba_[rp_tx]*512+rp_byte)) rp_dq_bad++;
        if (rp_byte == 0) rp_first[rp_tx] = t;
        if (!rp_streak) rp_visits++;
        rp_streak++;
        if (j_pi) rp_under++;
        rp_byte += 2;
        if (rp_byte == cnt_[rp_tx]*512) begin
            rp_end[rp_tx] = t;
            rp_tx++;
            rp_byte = 0;
        end
    end else if (rp_streak) begin
        if (rp_streak != 8) rp_badgroup++;
        rp_streak = 0;
    end
    if (rp_rel_head != rp_last_hw) begin
        if (rp_rel_head != rp_last_hw+1 || rp_last_hw >= rp_tx) rp_early++;
        rp_post[rp_last_hw] = t;
        rp_last_hw = rp_rel_head;
    end
end

task automatic rp_observe(input int target);
    int begin_tick, next_head;
    while (rp_seen < target) begin
        begin_tick = cyc-rp_origin;
        prd32(32'h1fff_0050, ls);
        rp_polls++;
        next_head = ls[21:16];
        if (ls[30:28] || !ls[31] || next_head < rp_seen || next_head > rp_n || rp_polls > 250000)
            $fatal(1, "reported list fault %h", ls);
        while (rp_seen < next_head) begin
            rp_visible[rp_seen] = cyc-rp_origin;
            rp_poll_begin[rp_seen] = begin_tick;
            rp_seen++;
        end
        if (rp_seen < target && rp_poll_pause > 0) #(10*rp_poll_pause);
    end
endtask

task automatic rp_trace_begin(input int rp_capture);
    // Both controls issue the same number of PI writes. Only the
    // recorder mode changes. 0x0b is the mixed-service guest's setting.
    pw32(32'h1fff_001c, rp_capture ? 32'h540b_0000 : 32'h5400_0000);
    pwr(32'h1fff_001e, 16'h6201);
endtask

task automatic rp_trace_finish(input int rp_capture);
    logic [15:0] rp_status, rp_code, rp_value;
    // Freeze and read back the real buffer through PI after scored work.
    pwr(32'h1fff_001e, 16'h6202);
    #1000;
    prd(32'h1fff_001c, rp_status);
    pwr(32'h1fff_001c, 16'h5400);
    if (rp_status[15] != (rp_capture != 0) || rp_status[14:13] || rp_status[0] ||
        rp_status[12:0] < 13'h0800 || rp_status[12:0] > 13'h1c00)
        $fatal(1,"invalid or truncated capture %h",rp_status);
    $display("TRSTATUS,%0d,%0d",rp_capture,rp_status);
    for (int i=0; i<(int'(rp_status[12:0])-'h800)/2; i++) begin
        prd(32'h1ffe_1000 + i*4, rp_code);
        prd(32'h1ffe_1002 + i*4, rp_value);
        $display("TRWORD,%0d,%0d,%0d,%0d",i,rp_code[15:13],rp_code[12:0],rp_value);
    end
    prd(32'h1fff_001c,rp_status);
    if (rp_status !== 16'h0800 || fails || ram.viol)
        $fatal(1,"recorder did not disarm cleanly %h",rp_status);
endtask

task replay_suite;
    string manifest, service_file;
    int f, n, start_pi, done_pi, before_poll, wrong0, total_bytes;
    int phase, bad_sd, bad_reads, bad_drive, empty, expected, wrong_case;
    int final_tick, serial, cost, until_tick, poll_floor;
    int rp_capture;
    rp_capture = -1;
    if ($value$plusargs("RAM_TRACE=%d", rp_capture) && !(rp_capture inside {0,11}))
        $fatal(1,"unused trace configuration");
    if (!$value$plusargs("RP=%s", manifest)) $fatal(1,"missing replay input");
    f = $fopen(manifest, "r");
    if (!f) $fatal(1,"missing replay plan");
    n = $fscanf(f, "%d %d %d %d %d %d", rp_n, rp_count, rp_poll_pause, phase, serial, wrong_case);
    if (n != 6 || rp_n < 0 || rp_n > 63 || rp_count < 0 || rp_count > RP_MAX ||
        rp_poll_pause < 0 || rp_poll_pause > 50000 || phase < 0 || phase > 781)
        $fatal(1,"invalid replay header");
    total_bytes = 0;
    for (int i=0; i<rp_n; i++) begin
        n = $fscanf(f,"%d %d %d",rp_base[i],cnt_[i],lba_[i]);
        if (n != 3 || cnt_[i] < 1 || cnt_[i] > 256 || rp_base[i] < 0 ||
            rp_base[i] % 512 || rp_base[i]+512*cnt_[i] > 'h4000000)
            $fatal(1,"invalid write %0d",i);
        total_bytes += 512*cnt_[i];
        for (int k=0; k<cnt_[i]*512; k+=2)
            ram.mem[(rp_base[i]+k)/2] = ~rp_pattern(lba_[i]*512+k);
    end
    expected = 0;
    for (int i=0; i<rp_count; i++) begin
        n = $fscanf(f,"%d %d %d %d %d",rp_addr[i],rp_bytes[i],rp_need[i],rp_src[i],rp_delay[i]);
        if (n != 5 || rp_need[i] < 0 || rp_need[i] > rp_n || rp_bytes[i] <= 0 ||
            (rp_bytes[i] & 7) || (rp_addr[i] & 7) || rp_addr[i]+rp_bytes[i] > 'h4000000 ||
            (!wrong_case && rp_addr[i] % 131072+rp_bytes[i] > 131072))
            $fatal(1,"invalid read %0d",i);
        expected += rp_bytes[i];
        if (!rp_need[i]) begin
            for (int k=0; k<rp_bytes[i]; k+=2) begin
                ram.mem[(rp_addr[i]+k)/2] = rp_pattern(rp_src[i]+k);
                if (wrong_case && ((rp_addr[i]+k) >> 17) != (rp_addr[i] >> 17))
                    ram.mem[(rp_addr[i]+k-131072)/2] = ~rp_pattern(rp_src[i]+k);
            end
        end
    end
    $fclose(f);
    card.lat = 17508; card.gap = 4; card.ncr = 5; GAPNS = 450;
    poll_floor = 0;
    if ($value$plusargs("COST=%s", service_file)) begin
        // Reuse the existing ordinal service model. Every job below is a
        // multiblock read ending in exactly one CMD12, indexed by card.stops.
        f = $fopen(service_file, "r");
        if (!f || rp_n > 44) $fatal(1,"invalid card service schedule");
        n = $fscanf(f,"%d",poll_floor);
        if (n != 1 || poll_floor < 0) $fatal(1,"invalid status sampling time");
        for (int i=0; i<rp_n; i++) begin
            n = $fscanf(f,"%d",cost);
            if (n != 1 || cost < 1 || cost > 100000 || cnt_[i] < 2)
                $fatal(1,"invalid SD command cost");
            card.service[i] = cost;
            $display("RCOST,%0d,%0d", i,cost);
        end
        card.use_service = 1;
        $fclose(f);
    end
    rset(6, 0); rset(16, 3); n64_reset = 1; #5000; unlock(); arm(6);
    pw32(32'h1fff_0050, 32'h5353);
    for (int i=0; i<rp_n; i++) job(i,rp_base[i]);
    if (rp_capture >= 0) rp_trace_begin(rp_capture);
    if (phase) #(phase*10);
    pw32(32'h1fff_0054, rp_n);
    rp_origin = cyc; rp_live = 1;
    nread = 0; nbad = 0; minfill = 99;
    if (serial) rp_observe(rp_n);
    for (int i=0; i<rp_count; i++) begin
        rp_slot = i;
        before_poll = cyc-rp_origin;
        if (rp_seen < rp_need[i]) rp_observe(rp_need[i]);
        // Negative delays encode earliest issue ticks, with no retroactive
        // launch if the bus was still serving an earlier request.
        until_tick = rp_delay[i] < 0 ? -rp_delay[i] - (cyc-rp_origin) : rp_delay[i];
        if (until_tick > 0) #(10*until_tick);
        start_pi = cyc-rp_origin;
        rp_floor = 99; wrong0 = rp_wrong;
        bad_reads = nbad; bad_drive = rp_oe; empty = rp_underflow;
        rp_in = 1;
        fburst(32'h1000_0000+rp_addr[i], rp_bytes[i]/2, 27.83, 40, 0);
        rp_in = 0;
        done_pi = cyc-rp_origin;
        $display("RPI,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                 i,rp_addr[i],rp_bytes[i],rp_need[i],rp_seen,before_poll,start_pi,rp_first_tick,
                 done_pi,rp_floor,rp_wrong-wrong0,nbad-bad_reads,rp_oe-bad_drive,rp_underflow-empty);
    end
    final_tick = cyc-rp_origin;
    if (poll_floor > final_tick) #(10*(poll_floor-final_tick));
    rp_observe(rp_n);
    if (card.use_service && card.stops != rp_n) $fatal(1,"service index mismatch");
    rp_live = 0;
    bad_sd = 0;
    for (int i=0; i<rp_n; i++) begin
        for (int k=0; k<cnt_[i]*512; k+=2)
            if (ram.mem[(rp_base[i]+k)/2] !== rp_pattern(lba_[i]*512+k)) bad_sd++;
        $display("RSD,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                 i,rp_base[i],cnt_[i],rp_first[i],rp_rx[i],rp_ack[i],rp_end[i],
                 rp_post[i],rp_poll_begin[i],rp_visible[i]);
    end
    $display("REND,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
        nread,rp_wrong,nbad,rp_first_bad,rp_oe,rp_underflow,rp_visits,rp_under,rp_block,rp_full,
        rp_refresh,rp_stopped,rp_polls,final_tick,cyc-rp_origin,bad_sd,ram.viol,rp_badaddr,rp_early,rp_badgroup);
    if (fails || rp_badaddr || rp_early || rp_badgroup || rp_dq_bad || bad_sd || ram.viol ||
        rp_seen != rp_n || rp_tx != rp_n || rp_last_hw != rp_n || rp_byte || rp_rx_byte || rp_ac_byte ||
        rp_rx_job != rp_n || rp_ac_job != rp_n || rp_visits*16 != total_bytes ||
        nread*2 != expected || rp_oe || rp_underflow || card.illegal || card.crcerr ||
        dut.sd_list_inst.error || dut.collect_pending || dut.sd_dma_scb.busy || dut.sd_scb.dat_busy ||
        (!wrong_case && (rp_wrong || nbad)) || (wrong_case && (!rp_wrong || !nbad)))
        $fatal(1, "replay integrity mismatch");
    if (rp_capture >= 0) rp_trace_finish(rp_capture);
    pw32(32'h1fff_0050, 0);
    arm(0);
    $display("REPLAY_OK");
endtask
