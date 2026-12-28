// Original list, one new ordinal at a time. Drive the same independent
// page geometry and payload cadence as the stock SPI pair. SPI is idle
// until the guest drains the list and releases ownership.
int fl_share=-1;
bit fl_live, fl_last;
int fl_dst,fl_rx,fl_acks,fl_stores,fl_visits,fl_under,fl_peak,fl_stop,fl_last_store;
int fl_first_rx,fl_first_wr,fl_peak_debt,fl_peak_collect,fl_overlap;

always @(negedge clk) if (fl_live) begin
    if (dut.sd_top_inst.sd_dat_inst.rx_write) begin
        if (!fl_rx) fl_first_rx=cyc;
        fl_rx++;
    end
    if (dut.sd_dma_mem_bus.ack) fl_acks++;
    if (j_rx_level>fl_peak) fl_peak=j_rx_level;
    if (dut.sd_scb.clock_stop) fl_stop++;
    if (j_pi) fl_overlap++;
    if ({cs,ras,cas,we}==4'b0100) begin
        if (dqm || ram.x!=fl_dst/2+fl_stores) $fatal(1,"list destination");
        if (!fl_stores) fl_first_wr=cyc;
        if (!fl_last) fl_visits++;
        if (j_pi) fl_under++;
        fl_stores++;
        fl_last_store=cyc;
    end
    fl_last=({cs,ras,cas,we}==4'b0100);
    if (fl_rx-2*fl_stores>fl_peak_debt) fl_peak_debt=fl_rx-2*fl_stores;
    if (j_fill>fl_peak_collect) fl_peak_collect=j_fill;
end

task automatic fl_clear(input int slot);
    fl_dst=32'h02000000+slot*131072;
    fw_pi_slot=1-slot;
    fl_rx=0; fl_acks=0; fl_stores=0; fl_visits=0; fl_under=0; fl_peak=0;
    fl_stop=0; fl_last_store=0; fl_first_rx=0; fl_first_wr=0; fl_last=0;
    fl_peak_debt=0; fl_peak_collect=0; fl_overlap=0;
endtask

task automatic fl_one(input int id,input int slot,input int lba,input int count,
                      input int prev_lba,input int prev_count,input int offset_ticks);
    int start,t0,done,prev_at,prev_end,poll,returned,old,next;
    logic [31:0] snapshot;
    old=id%64; next=(old+1)%64;
    fl_clear(slot);
    prev_at=-1; prev_end=-1;
    if (dut.list_status[21:16]!=old || dut.list_status[5:0]!=old ||
        dut.list_status[31:28]!=8 || dut.list_status[15]) $fatal(1,"list slot busy");
    lba_[old]=lba; cnt_[old]=count;
    start=cyc;
    job(old,fl_dst);
    fl_live=1;
    pw32(32'h1fff0054,next);
    t0=cyc;
    fork
        begin
            // This passive observation timestamps internal availability.
            // Only the later guest PI status read permits publication.
            while (dut.list_status[21:16]!=next) begin
                @(negedge clk);
                if (dut.list_status[30] || cyc-t0>4000000)
                    $fatal(1,"failed list transfer %d %x",id,dut.list_status);
            end
            done=cyc;
            fl_live=0;
            if (fl_rx!=count*512 || fl_acks!=count*256 || fl_stores!=fl_acks ||
                dut.collect_pending || dut.sd_dma_scb.busy || dut.sd_scb.dat_busy ||
                card.crcerr || card.illegal || ram.viol || fl_last_store>done)
                $fatal(1,"list completion %d rx %d ack %d writes %d",id,fl_rx,fl_acks,fl_stores);
            if (fl_visits*(fl_share ? 8 : 1)!=fl_stores) $fatal(1,"write visit changed");
        end
        begin
            if (prev_count && offset_ticks>=0) begin
                if (offset_ticks>798)
                    while (cyc-t0<offset_ticks-798) @(negedge clk);
                fw_bus(id,0,prev_lba,prev_count);
                prev_at=fw_payload_at-t0;
                prev_end=cyc-t0;
            end
        end
    join
    poll=cyc;
    prd32(32'h1fff0050,snapshot);
    returned=cyc;
    if (snapshot[31:28]!=8 || snapshot[21:16]!=next || snapshot[15] || snapshot[5:0]!=next)
        $fatal(1,"invalid list return %x",snapshot);
    lba_[0]=lba; cnt_[0]=count;
    if (lbad(fl_dst,1)!=0) $fatal(1,"bad list landing");
    if (prev_count && offset_ticks<0) begin
        fw_bus(id,0,prev_lba,prev_count);
        prev_at=fw_payload_at-t0;
        prev_end=cyc-t0;
    end
    if (prev_count) begin
        if (fw_payload_words!=prev_count*256) $fatal(1,"short previous PI");
        fw_pi_slot=slot;
        fw_bus(id,1,lba,count);
        if (fw_payload_words!=count*256) $fatal(1,"short joined PI");
    end
    $display("FW_LIST,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
             id,slot,lba,count,prev_lba,prev_count,offset_ticks,done-t0,prev_at,prev_end,
             fl_overlap,fl_acks,fl_stores,fl_rx,fl_stop,fl_peak,fl_visits,fl_under,fl_peak_debt,
             fl_peak_collect,fl_first_rx-t0,fl_first_wr-t0,fl_last_store-t0,
             t0-start,poll-t0,returned-t0,snapshot[21:16]);
endtask
