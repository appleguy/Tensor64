// Exercise one contiguous pair both with and without a carry. Even
// on a poisoned block, never advance HEAD past verified data.
task return_test;
    int dest, badbytes, good, old, wrong;
    int old_joins, old_stops, old_cmds, skew, first_delay;
    if (!(follow_mode inside {0,4})) $fatal(1,"unsupported selection");
    rset(6,0); rset(16,3); n64_reset=1; #5000; unlock(); arm(6);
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
        dest = 'h02000000 + t*'h20000;
        lba_[0] = 75000+300*t; lba_[1] = lba_[0]+111;
        old_joins=joins; old_stops=card.stops; old_cmds=card.cmds;
        old=card.delay_events;
        card.delay_ps=first_delay; card.skew_ps=skew;
        pw32(32'h1fff_0050, 32'h5353);
        jobs(dest,2);
        lwait(180000); #20000;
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
        pw32(32'h1fff_0050,0);
        card.delay_ps=0; card.skew_ps=0;
    end
    arm(0);
    $display("DATRETURN_OK");
endtask
