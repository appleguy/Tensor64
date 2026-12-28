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
        dest = 'h02000000 + t*'h20000;
        lba_[0] = $test$plusargs("WINDOW") ? 78600 : 75000+300*t;
        lba_[1] = lba_[0]+111;
        edge_case=t; edge_dest=dest; edge_start=0; edge_count=0; edge_bad=0; edge_first=-1;
        edge_live=$test$plusargs("WINDOW");
        old_joins=joins; old_stops=card.stops; old_cmds=card.cmds;
        old=card.delay_events;
        card.delay_ps=first_delay; card.skew_ps=skew;
        pw32(32'h1fff_0050, 32'h5353);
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
        pw32(32'h1fff_0050,0);
        card.delay_ps=0; card.skew_ps=0;
    end
    arm(0);
    $display("DATRETURN_OK");
endtask
