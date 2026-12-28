// The guest drains a confirmed page through FAST while the MCU services
// one ordinary SD_READ into the other page. No descriptor list or collector.
int fp_active, fp_acks, fp_landed, fp_rx, fp_halt, fp_blocked, fp_overrun;
always @(negedge clk) if (fw_pairing && fw_live) begin
    if (j_pi) begin
        fp_active++;
        if (dut.sd_dma_mem_bus.ack) fp_acks++;
        if ({cs,ras,cas,we}==4'b0100) fp_landed++;
        if (dut.sd_top_inst.sd_dat_inst.rx_write) fp_rx++;
        if (dut.sd_scb.clock_stop) fp_halt++;
        if (dut.sd_dma_mem_bus.request && !dut.sd_dma_mem_bus.ack) fp_blocked++;
    end
    if (dut.sd_scb.dat_error) fp_overrun++;
end

task automatic fp_one(input int id,input int slot,input int lba,input int count,
                      input int prev_lba,input int prev_count,input int offset_ticks);
    int addr,t0,done,prev_at,prev_end;
    logic [31:0] value;
    fw_sd_slot=slot; fw_pi_slot=1-slot;
    addr=FJ_DEST+slot*131072;
    fp_active=0; fp_acks=0; fp_landed=0; fp_rx=0; fp_halt=0; fp_blocked=0; fp_overrun=0;
    prev_at=-1; prev_end=-1;
    prd32(FJ_SCR,value);
    if (value[31]) $fatal(1,"previous command still busy");
    fj_issue("I",lba,0);
    fj_check_request("I",lba,0);
    fj_reply(lba,0,0);
    fj_scr("I",0,0);
    fj_issue("s",addr,count);
    t0=cyc;
    fork
        begin
            fj_check_request("s",addr,count);
            fw_read(id,0,lba,count,1,0);
            fj_reply(32'h02000000+slot*131072,count,0);
            done=cyc;
        end
        begin
            if (prev_count && offset_ticks>=0) begin
                // Position PI using the measured guest publication, FAST
                // entry and launch interval, net of the bench's arm PIO.
                if (offset_ticks>798)
                    while (cyc-t0<offset_ticks-798) @(negedge clk);
                fw_bus(id,0,prev_lba,prev_count);
                prev_at=fw_payload_at-t0;
                prev_end=cyc-t0;
            end
        end
    join
    fj_scr("s",0,0);
    prd32(FJ_SCR+4,value);
    if (value!==32'h02000000+slot*131072) $fatal(1,"lost reply address");
    prd32(FJ_SCR+8,value);
    if (value!==count) $fatal(1,"lost reply count");
    if (prev_count && offset_ticks<0) begin
        fw_bus(id,0,prev_lba,prev_count);
        prev_at=fw_payload_at-t0;
        prev_end=cyc-t0;
    end
    if (prev_count) begin
        if (fw_payload_words!=prev_count*256) $fatal(1,"first page truncated");
        fw_pi_slot=slot;
        fw_bus(id,1,lba,count);
        if (fw_payload_words!=count*256) $fatal(1,"second page truncated");
    end
    $display("FW_PAIR,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
             id,slot,lba,count,prev_lba,prev_count,offset_ticks,done-t0,prev_at,prev_end,
             fp_active,fp_acks,fp_landed,fp_rx,fp_halt,fp_blocked,fp_overrun,fw_peak);
endtask

task automatic fw_pair_suite();
    string manifest;
    int f,n,rc,lba,count,prev_lba,prev_count,first,second,slot;
    int lead[0:3];
    if (!$value$plusargs("FWPAIR=%s",manifest)) $fatal(1,"pair input");
    f=$fopen(manifest,"r");
    if (!f || $fscanf(f,"%d",n)!=1 || n<1 || n>128) $fatal(1,"bad pair manifest");
    fw_stage_only=1; fw_pairing=1; fw_arm=2; fw_pause=28;
    if ($value$plusargs("FWLIST=%d",fl_share)) begin
        if (fl_share<0 || fl_share>1) $fatal(1,"expected FWLIST=0 or 1");
        pw32(32'h1fff0050,fl_share ? 32'h5353 : 32'h5351);
    end
    for (int i=0;i<n;i++) begin
        rc=$fscanf(f,"%d %d %d %d %d %d",prev_lba,prev_count,lba,count,first,second);
        if (rc!=6 || count<1 || count>256 || prev_count<1 || prev_count>256 ||
            first<1 || second<1) $fatal(1,"pair vector %0d",i);
        slot=i%2;
        // Reuse the confirmed initial page as the same PI donor in each
        // matched comparison. Verify the second page after each reply.
        lead[0]=-1; lead[1]=0; lead[2]=first; lead[3]=second;
        for (int k=0;k<5;k++) begin
            if (fl_share>=0)
                fl_one(5*i+k,k ? 1-slot : slot,k ? lba : prev_lba,k ? count : prev_count,
                       k ? prev_lba : 0,k ? prev_count : 0,k ? lead[k-1] : -1);
            else
                fp_one(5*i+k,k ? 1-slot : slot,k ? lba : prev_lba,k ? count : prev_count,
                       k ? prev_lba : 0,k ? prev_count : 0,k ? lead[k-1] : -1);
        end
    end
    $fclose(f);
    if (fl_share>=0) begin
        pw32(32'h1fff0050,0);
        prd32(32'h1fff0050,ls);
        if (ls[31] || ls[15] || dut.collect_pending || dut.share ||
            dut.sd_dma_scb.busy || dut.sd_scb.dat_busy) $fatal(1,"list cleanup");
        $display("FW_LIST_OFF,%0d,%0d",fl_share,ls[21:16]);
    end
    if (ram.viol || fails) $fatal(1,"fixture failed");
    $display("FW_PAIR_OK,%0d",n);
endtask
