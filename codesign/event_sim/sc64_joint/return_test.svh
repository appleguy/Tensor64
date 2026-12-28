// Measure the phase of the actual registered DAT sample. At a coincident
// rising SD clock, the old card value belongs to the preceding edge.
time sample_latest, sample_earlier;
int sample_record = -1, sample_logged;
wire sample_now = dut.sd_top_inst.sd_clk_rising;
always @(posedge sd_clk) begin
    sample_earlier = sample_latest;
    sample_latest = $time;
end
always @(negedge clk) begin
    if (sample_record>=0 && !sample_logged && sample_now &&
        dut.sd_top_inst.sd_dat_inst.state==2 && dut.sd_top_inst.sd_dat_inst.counter==512) begin
        sample_logged=1;
        $display("PHASE,%0d,%0d,%0d,%0d",sample_record,dut.sd_scb.clock_mode,
            sample_latest-sample_earlier,($time-5)-(($time-5)>sample_latest ? sample_latest : sample_earlier));
    end
end

// Observe each edge around one rearmed block without driving any state.
int edge_case = -1, edge_dest, edge_start, edge_count, edge_bad, edge_first;
bit edge_live;
`define DATRX dut.sd_top_inst.sd_dat_inst
always @(negedge clk) if (edge_live) begin
    if (!edge_start && card.lba == lba_[1]-1 && card.st == 2 && card.i >= 1035)
        edge_start = cyc;
    if (edge_start && cyc-edge_start < 96)
        $display("DATAEDGE,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
            edge_case,cyc-edge_start,sd_clk,dut.sd_top_inst.sd_clk_rising,dut.sd_scb.clock_stop,
            dut.sd_scb.hold_last,`DATRX.preserve_sample,card.st,card.i,card.raw_drive,card.at_host,
            `DATRX.sd_dat_in,`DATRX.state,`DATRX.counter,`DATRX.blocks_remaining,
            `DATRX.rx_write,`DATRX.rx_wdata,dut.sd_list_inst.head,dut.sd_scb.dat_error);
    if ({cs,ras,cas,we} == 4'b0100 && ram.x*2 >= edge_dest + 111*512) begin
        if (ram.x*2 != edge_dest + 111*512 + edge_count*2) $fatal(1,"misordered second job");
        if (dq !== rp_pattern(lba_[1]*512 + edge_count*2)) begin
            if (!edge_bad) begin
                edge_first = edge_count;
                $display("EDGEFAIL,%0d,%0d,%0d,%0d,%0d",edge_case,edge_count,
                    rp_pattern(lba_[1]*512 + edge_count*2),dq,cyc-edge_start);
            end
            edge_bad++;
        end
        edge_count++;
    end
end
`undef DATRX

// Exercise one contiguous pair both with and without a carry. Even
// on a poisoned block, never advance HEAD past verified data.
// Recovery runs only after an observed fault. Never treat speculative
// writes after the exclusive HEAD as consumable, even if DMA is idle.
task automatic return_retry(input int t, input int dest, input int retired, input int mode);
    int saved_hint, saved_lba, prior, before_cmds, before_stops, before_joins;
    int finished, retries, bad_prefix, bad_all, low, count;
    logic [31:0] scr;
    if (!(mode inside {2,3}) || !(retired inside {0,1})) $fatal(1,"bad retry setup");
    do prd32(32'h1fff_0050,ls); while (ls[15]);
    if (!ls[30] || ls[21:16]!=retired) $fatal(1,"moving abort");
    saved_hint=follow_mode;
    saved_lba=lba_[0];
    low=dest+retired*111*512;
    count=2-retired;
    pw32(32'h1fff_0050,0); arm(0);
    if ($test$plusargs("STOPFIRST")) begin
        rset(16,0);
        if (dut.sd_scb.clock_mode!=0 || sd_clk) $fatal(1,"clock did not stop");
        $display("DATCLOCK,%0d,0,%0d",t,mode);
    end
    rset(16,mode);
    rget(16,scr);
    if (scr[1:0]!=mode) $fatal(1,"mode not written by MCU");
    before_cmds=card.cmds; before_stops=card.stops; before_joins=joins;
    // Preserve all injected card delays during this fresh list.
    follow_mode=0;
    if (retired) lba_[0]=lba_[1];
    arm(6);
    pw32(32'h1fff_0050,32'h5353);
    prior=cyc;
    sample_record=100+t; sample_logged=0;
    jobs(low,count);
    lwait(180000); #20000;
    do prd32(32'h1fff_0050,ls); while (ls[15]);
    finished=cyc-prior;
    retries=ls[21:16];
    lba_[0]=saved_lba;
    bad_prefix=lbad(dest,retired+retries);
    bad_all=lbad(dest,2);
    if (bad_prefix || retries>count || ls[5:0]!=count ||
        ls[30] != (retries!=count) || joins!=before_joins || !ls[31] ||
        dut.sd_scb.clock_stop || dut.sd_scb.cmd_busy || dut.sd_scb.dat_busy ||
        dut.sd_dma_scb.busy || dut.collect_pending || card.illegal || card.crcerr ||
        card.delay_faults || ram.viol || fails) $fatal(1,"unsafe retry");
    nread=0; nbad=0;
    if (!ls[30]) begin
        // Entire pair is inside one aligned 128 KiB page.
        for (int k=0;k<2;k++) fburst(32'h1000_0000+dest+k*56832,28416,27.83,40,0);
        if (bad_all || nbad || nread!=56832) $fatal(1,"post-retry PI data");
    end
    $display("DATRETRY,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
         t,mode,retired,count,retries,ls[30],bad_prefix,bad_all,card.cmds-before_cmds,
         card.stops-before_stops,nread,nbad,finished,card.delay_ps);
    pw32(32'h1fff_0050,0); arm(0);
    follow_mode=saved_hint;
    if ($test$plusargs("STOPFIRST")) begin
        rset(16,0);
        if (dut.sd_scb.clock_mode!=0 || sd_clk) $fatal(1,"clock did not stop before restore");
        $display("DATCLOCK,%0d,0,3",t);
    end
    rset(16,3); arm(6);
endtask

task return_test;
    int dest, badbytes, good, old, wrong;
    int old_joins, old_stops, old_cmds, skew, first_delay, retry_mode;
    retry_mode=0;
    void'($value$plusargs("RETRY=%d", retry_mode));
    if (!(follow_mode inside {0,4})) $fatal(1,"unsupported selection");
    if ($test$plusargs("RX25") && (!$test$plusargs("WINDOW") || retry_mode))
        $fatal(1,"RX25 needs WINDOW without retry");
    rset(6,0); rset(16,$test$plusargs("RX25") ? 2 : 3); n64_reset=1; #5000; unlock(); arm(6);
    card.lat = 500;
    cnt_[0]=111; cnt_[1]=111;
    for (int t=0; t<16; t++) begin
        card.gap = (t>=8) ? 0 : 4;
        case (t%8)
            0: begin first_delay=0; skew=0; end
            1: begin first_delay=6000; skew=0; end
            2: begin first_delay=11338; skew=0; end
            3: begin first_delay=11838; skew=0; end
            4: begin first_delay=12338; skew=0; end
            5: begin first_delay=11338; skew=500; end
            6: begin first_delay=11338; skew=1000; end
            default: begin first_delay=0; skew=0; end
        endcase
        if ($test$plusargs("WINDOW")) begin
            skew=0;
            case (t%8)
                0: first_delay=11338;
                1: first_delay=11990;
                2: first_delay=11999;
                3: first_delay=12001;
                4: first_delay=12010;
                5: first_delay=12338;
                6: first_delay=14000;
                default: first_delay=0;
            endcase
        end
        // At 25 MHz the two RX enables can be checked on the same sectors.
        if ($test$plusargs("RX25")) begin
            case (t%8)
                0: first_delay=0;
                1: first_delay=6000;
                2: first_delay=11999;
                3: first_delay=12001;
                4: first_delay=12338;
                5: first_delay=21999;
                6: first_delay=22001;
                default: begin first_delay=11338; skew=1000; end
            endcase
        end
        dest = 'h02000000 + t*'h20000;
        lba_[0] = $test$plusargs("WINDOW") ? 78600 : 75000+300*t;
        lba_[1] = lba_[0]+111;
        edge_case=t; edge_dest=dest; edge_start=0; edge_count=0; edge_bad=0; edge_first=-1;
        edge_live=$test$plusargs("WINDOW");
        old_joins=joins; old_stops=card.stops; old_cmds=card.cmds;
        old=card.delay_events;
        card.delay_ps=first_delay; card.skew_ps=skew;
        pw32(32'h1fff_0050, 32'h5353);
        sample_record=t; sample_logged=0;
        jobs(dest,2);
        lwait(180000); #20000;
        if (edge_live) begin
            edge_live=0;
            prd32(32'h1fff_0050,ls);
            $display("EDGEWRITE,%0d,%0d,%0d,%0d",t,edge_count,edge_bad,edge_first);
        end
        good=ls[21:16];
        wrong=lbad(dest,good);
        badbytes=lbad(dest,2);
        $display("DATRETURN,%0d,%0d,%0d,%0d,%0d,%h,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
            t,follow_mode,card.gap,first_delay,skew,ls,good,wrong,badbytes,
            joins-old_joins,card.cmds-old_cmds,card.stops-old_stops,card.delay_events-old);
        if (good>2 || wrong || (good==2 && ls[30]) || (good<2 && !ls[30]) ||
            dut.sd_scb.clock_stop || dut.sd_scb.cmd_busy || dut.sd_scb.dat_busy ||
            dut.sd_dma_scb.busy || dut.collect_pending || card.illegal || card.crcerr ||
            card.delay_faults || (first_delay && old==card.delay_events) || ram.viol || fails)
            $fatal(1,"unsafe handoff or bad delay model %0d",t);
        if (retry_mode && ls[30]) return_retry(t,dest,good,retry_mode);
        else pw32(32'h1fff_0050,0);
        card.delay_ps=0; card.skew_ps=0;
    end
    arm(0);
    $display("DATRETURN_OK");
endtask
