// Two neighboring stable slots. Keep one elapsed time base through a
// possible sticky error, MCU clock switch and fresh suffix publication.
int seam_overlap, seam_split;
always @(negedge clk) begin
    if (rp_live && rp_in && {cs,ras,cas,we} == 4'b0100) seam_overlap++;
    // Only the card stream selects this intervention. No controller signal
    // changes pin timing. Keep it in force during the retry as well.
    if (seam_split==2 && card.lba==lba_[1]) card.skew_ps=1000;
end

task automatic seam_attempt(input int attempt, input int kept, input int clk_mode,
                            inout int piece, inout int ack, output int retired);
    int first, begin_poll, stop_tick, begin_pi, before_cmds, before_stops, before_joins;
    int before_polls, fault_tick, tail_tick, next_head, prev_ack;
    if (kept) begin
        rp_base[0]=rp_base[1]; lba_[0]=lba_[1]; cnt_[0]=cnt_[1];
    end
    rp_n=2-kept; rp_seen=0; rp_last_hw=0; rp_tx=0; rp_byte=0;
    rp_ac_job=0; rp_ac_byte=0; rp_rx_job=0; rp_rx_byte=0;
    rp_streak=0; rp_visits=0; rp_under=0; rp_dq_bad=0; rp_full=0;
    rp_polls=0; rp_block=0; rp_stopped=0; seam_overlap=0;
    for (int i=0;i<2;i++) begin
        rp_first[i]=-1; rp_rx[i]=-1; rp_ack[i]=-1; rp_end[i]=-1;
        rp_post[i]=-1; rp_visible[i]=-1; rp_poll_begin[i]=-1;
    end
    fault_tick=-1;
    before_cmds=card.cmds; before_stops=card.stops; before_joins=joins;
    pw32(32'h1fff_0050,32'h5353);
    for (int i=0;i<rp_n;i++) job(i,rp_base[i]);
    pw32(32'h1fff_0054,rp_n);
    if (!attempt) rp_origin=cyc;
    tail_tick=cyc-rp_origin;
    sample_record=attempt; sample_logged=0;
    rp_live=1;
    while (piece<rp_count) begin
        first=cyc-rp_origin;
        before_polls=rp_polls;
        while (kept+rp_seen < rp_need[piece]) begin
            begin_poll=cyc-rp_origin;
            prd32(32'h1fff_0050,ls);
            rp_polls++;
            next_head=ls[21:16];
            if (!ls[31] || next_head<rp_seen || next_head>rp_n || ls[5:0]!=rp_n || rp_polls>50000)
                $fatal(1,"seam status %h",ls);
            if (ls[30]) begin
                fault_tick=cyc-rp_origin;
                break;
            end
            while (rp_seen<next_head) begin
                rp_visible[rp_seen]=cyc-rp_origin;
                rp_poll_begin[rp_seen]=begin_poll;
                rp_seen++;
            end
            if (kept+rp_seen < rp_need[piece]) #(10*rp_poll_pause);
        end
        if (fault_tick>=0) break;
        if (kept+rp_seen < rp_need[piece] || rp_addr[piece] != 'h02839000+ack)
            $fatal(1,"missing read release");
        rp_slot=piece; rp_floor=99;
        prev_ack=ack; begin_pi=cyc-rp_origin; rp_in=1;
        fburst(32'h1000_0000+rp_addr[piece],rp_bytes[piece]/2,27.83,40,0);
        rp_in=0;
        if (nbad || rp_wrong || rp_oe || rp_underflow || !rp_floor)
            $fatal(1,"seam pin mismatch");
        ack+=rp_bytes[piece];
        $display("SEAMPI,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
            attempt,piece,rp_addr[piece],rp_bytes[piece],kept+rp_seen,first,begin_pi,
            rp_first_tick,cyc-rp_origin,rp_floor,rp_polls-before_polls,prev_ack,ack);
        piece++;
    end
    while (ls[15]) begin
        prd32(32'h1fff_0050,ls);
        if (++rp_polls>50000) $fatal(1,"did not idle after failure");
    end
    rp_live=0;
    stop_tick=cyc-rp_origin;
    retired=kept+ls[21:16];
    if (ls[30]!=(fault_tick>=0) || retired!=kept+rp_seen || lbad(rp_base[0],rp_seen) ||
        rp_early || rp_badaddr || rp_badgroup || rp_streak || card.illegal || card.crcerr ||
        card.delay_faults || ram.viol || fails || !ls[31] || dut.sd_scb.clock_stop ||
        dut.sd_scb.cmd_busy || dut.sd_scb.dat_busy || dut.sd_dma_scb.busy || dut.collect_pending)
        $fatal(1,"seam ordering or drain failed %h",ls);
    for (int i=0;i<rp_n;i++)
        $display("SEAMSD,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
            attempt,i+kept,lba_[i],rp_base[i],rp_first[i],rp_rx[i],rp_ack[i],rp_end[i],
            rp_post[i],rp_poll_begin[i],rp_visible[i]);
    $display("SEAMTRY,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
        attempt,clk_mode,kept,tail_tick,stop_tick,ls,retired,fault_tick,ack,rp_polls,
        rp_visits,seam_overlap,rp_dq_bad,rp_block,rp_full,rp_stopped,
        card.cmds-before_cmds,card.stops-before_stops,joins-before_joins);
    pw32(32'h1fff_0050,0); arm(0);
endtask

task seam_suite;
    int ps, gap_clocks, recovery_mode, piece, ack, retired, total, clock_tick;
    logic [31:0] scr;
    if (rp_n!=2 || rp_count!=5 || cnt_[0]!=111 || cnt_[1]!=111 ||
        lba_[1]!=lba_[0]+111 || rp_base[1]!=rp_base[0]+56832 || !(follow_mode inside {0,4}))
        $fatal(1,"expected the stable213 125/126 fixture");
    if (!$value$plusargs("DATPS=%d",ps) || !$value$plusargs("SGAP=%d",gap_clocks) ||
        !$value$plusargs("SPLIT=%d",seam_split) || !$value$plusargs("RETRY=%d",recovery_mode) ||
        ps<8000 || ps>22000 || !(gap_clocks inside {0,4}) || !(seam_split inside {0,1,2}) ||
        !(recovery_mode inside {2,3})) $fatal(1,"invalid seam stimulus");
    $display("SEAMCFG,%0d,%0d,%0d,%0d,%0d,%0d",follow_mode,gap_clocks,ps,seam_split,
             recovery_mode,rp_poll_pause);
    rset(6,0); rset(16,3); n64_reset=1; #5000; unlock(); arm(6);
    card.lat=17508; card.gap=gap_clocks; card.ncr=5; GAPNS=450;
    card.delay_ps=ps-8000; card.skew_ps=seam_split==1 ? 1000 : 0;
    piece=0; ack=0; nread=0; nbad=0;
    seam_attempt(0,0,3,piece,ack,retired);
    total=retired;
    if (retired<2) begin
        follow_mode=0;
        rset(16,0);
        if (dut.sd_scb.clock_mode!=0 || sd_clk) $fatal(1,"failed to stop clock");
        clock_tick=cyc-rp_origin;
        rset(16,recovery_mode);
        rget(16,scr);
        if (scr[1:0]!=recovery_mode) $fatal(1,"failed to set clock");
        $display("SEAMCLOCK,%0d,%0d,%0d",clock_tick,cyc-rp_origin,recovery_mode);
        arm(6);
        seam_attempt(1,retired,recovery_mode,piece,ack,total);
        rset(16,0);
        if (dut.sd_scb.clock_mode!=0 || sd_clk) $fatal(1,"failed to stop after retry");
        rset(16,3);
    end
    if (ack!=56832*total || ack!=2*nread || rp_wrong || nbad || card.delay_faults ||
        (ps>8000 && !card.delay_events)) $fatal(1,"incorrect final release");
    $display("SEAMEND,%0d,%0d,%0d,%0d,%0d,%0d,%0d",total,piece,ack,nread,rp_wrong,nbad,card.delay_events);
    $display("SEAM_OK");
endtask
