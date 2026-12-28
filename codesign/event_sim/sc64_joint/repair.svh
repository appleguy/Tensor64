// One-shot card faults on the stock ledger. Only a PI status observation
// and drain authorize recovery. Internal taps below are assertions.
int rr_job, rr_sector, rr_kind;
int rr_done, rr_extra, rr_early_pause;
bit rr_pending_data;

// A multi-block card can already offer the next block before CMD12.
// Only arm the missing-data injection after the preceding stop, so
// that speculative block cannot consume a fault for a later command.
always @(negedge clk) if (rr_pending_data && card.stops==rr_job) begin
    card.no_data=lba_[rr_job]+rr_sector;
    rr_pending_data=0;
    $display("LINJECT,%0d,%0d,%0d",rr_job,card.stops,card.no_data);
end

task automatic rr_arm;
    rr_done=0; rr_extra=0; rr_early_pause=0;
    if (!$value$plusargs("FAIL_JOB=%d",rr_job)) rr_job=-1;
    if (rr_job>=0) begin
        if (!$value$plusargs("FAIL_SECTOR=%d",rr_sector) ||
            !$value$plusargs("FAIL_KIND=%d",rr_kind) ||
            rr_job>=rp_n || rr_sector<0 || rr_sector>=cnt_[rr_job] ||
            (rr_kind==1 && rr_sector) || !(rr_kind inside {0,1,2}) ||
            rp_n>=44 || follow_mode || ld_fixed || card.paid)
            $fatal(1,"invalid recovery stimulus");
        case (rr_kind)
            0: card.bad_crc=lba_[rr_job]+rr_sector;
            1: card.no_resp=lba_[rr_job];
            2: rr_pending_data=1;
        endcase
    end
endtask

task automatic rr_restart(input int launch, input int span, inout int returned, inout int next_head);
    int snapshot, drain, kept, written, received, accepted, prior, tail_tick, slot;
    int errors, first_dirty, prior_seen, wrong;
    snapshot=cyc-rp_origin;
    prior_seen=rp_seen;
    if (rr_done || rr_job<0 || !ls[31] || !ls[30] || ls[5:0]!=((ld_sent+rp_ring_origin)&63))
        $fatal(1,"unexpected list error %h",ls);
    // Error can be visible while CMD12 or the DMA abort is in progress.
    while (ls[15]) begin
        prd32(32'h1fff_0050,ls);
        if ((cyc-rp_origin)-snapshot>20000000) $fatal(1,"drain timeout");
    end
    returned=cyc-rp_origin;
    drain=returned;
    kept=(ls[21:16]-rp_ring_origin)&63;
    next_head=kept;
    slot=ls[21:16];
    if (!ls[31] || !ls[30] || ls[29]!=(rr_kind==2) || ls[28]!=(rr_kind!=2) ||
        ls[5:0]!=((ld_sent+rp_ring_origin)&63) || kept!=rr_job || kept<rp_seen ||
        kept>=ld_sent || rp_last_hw!=kept || dut.sd_scb.dat_busy || dut.sd_dma_scb.busy ||
        dut.sd_scb.clock_stop || dut.sd_scb.cmd_busy || dut.collect_pending ||
        rp_streak || rp_early || rp_badaddr || rp_badgroup || ram.viol || card.stops!=kept+1)
        $fatal(1,"error did not drain at first unretired job %h kept=%0d",ls,kept);
    written=(rp_tx-kept)*cnt_[kept]*512+rp_byte;
    received=(rp_rx_job-kept)*cnt_[kept]*512+rp_rx_byte;
    accepted=(rp_ac_job-kept)*cnt_[kept]*512+rp_ac_byte;
    first_dirty=rr_sector*512+250;
    errors=rp_dq_bad;
    if (written<0 || written>cnt_[kept]*512 || written%16 || written>accepted ||
        accepted>received || received>cnt_[kept]*512 ||
        errors!=(rr_kind==0 && written>first_dirty))
        $fatal(1,"fault writes or CRC mismatch %0d %0d %0d %0d",written,accepted,received,errors);
    // Leave all memory untouched. The new DMA must overwrite any bad data.
    wrong=0;
    for (int off=0;off<written;off+=2)
        if (ram.mem[(rp_base[kept]+off)/2] !== rp_pattern(lba_[kept]*512+off)) wrong++;
    if (wrong!=errors) $fatal(1,"SDRAM mismatch does not match DQ");
    rp_live=0;
    prior=rp_ring_origin;
    pw32(32'h1fff_0050,32'h5353);
    prd32(32'h1fff_0050,ls);
    if (!ls[31] || ls[30:28] || ls[21:16] || ls[15] || ls[5:0])
        $fatal(1,"restart not empty %h",ls);
    // Normalize the first fresh slot to the original descriptor ordinal.
    // Keep the old contiguous PI ACK and all previously joined fragments.
    rp_ring_origin=(-kept)&63;
    rp_tx=kept; rp_byte=0; rp_rx_job=kept; rp_rx_byte=0; rp_ac_job=kept; rp_ac_byte=0;
    rp_dq_bad=0; rp_visits-=written/16;
    rp_first[kept]=-1; rp_rx_first[kept]=-1; rp_rx[kept]=-1; rp_ack[kept]=-1; rp_end[kept]=-1;
    // Stock card indexes the conditioned starts by number of CMD12s.
    // Reuse the failed command's original delay for its one retry.
    for (int j=rp_n-1;j>=kept;j--) card.service[j+1]=card.service[j];
    for (int j=kept;j<ld_sent;j++) job(j,rp_base[j]);
    rp_live=1;
    pw32(32'h1fff_0054,ld_sent-kept);
    tail_tick=cyc-rp_origin;
    rr_done=1; rr_extra=tail_tick-launch-span;
    if (rr_extra<0) $fatal(1,"missing restart duration");
    if (ld_posted==1) rr_early_pause=rr_extra;
    $display("LRETRY,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
        ld_action,rr_job,rr_sector,rr_kind,prior,slot,kept,ld_sent,prior_seen,launch,snapshot,
        drain,tail_tick,received,accepted,written,errors,rr_extra,rr_early_pause,
        ld_ack[0],ld_ack[1],ld_ack[2],ld_ack[3],ld_reads,rp_ring_origin);
endtask
