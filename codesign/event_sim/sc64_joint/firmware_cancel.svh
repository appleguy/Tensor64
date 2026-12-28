// On every interruption the guest discards the destination. Probe both
// transport re-entry paths without forcing the card or the DUT idle.
localparam int FA_CTL=32'h1fff0050, FA_TAIL=32'h1fff0054, FA_PRIOR=32'd94000;

task automatic fa_release();
    logic [31:0] st;
    pw32(FA_CTL,0);
    prd32(FA_CTL,st);
    if (st[31] || st[15] || dut.collect_pending || dut.share || dut.sd_dma_scb.busy ||
        dut.sd_scb.dat_busy || dut.sd_scb.cmd_busy || dut.sd_scb.card_busy ||
        dut.burst_request || dut.burst_take || card.st || card.doe)
        $fatal(1,"not idle on return %x",st);
endtask

task automatic fa_one(input int id,input int kind,input int n);
    int lba,start,inject,ack,write_count,fill,prior_state,issued,stops,polls;
    logic [31:0] st,observed,cfg_before,cfg_after;
    lba=100000+1024*id;
    pw32(FA_CTL,32'h5353);
    prd32(FA_CTL,st);
    if (st!=32'h80000000) $fatal(1,"not fresh %x",st);
    fl_clear(1);
    lba_[0]=lba; cnt_[0]=n;
    job(0,fl_dst);
    case (kind)
        0: card.bad_crc=lba+n-1;
        1: card.no_resp=lba;
        2: card.no_data=lba;
        default: begin end
    endcase
    issued=card.cmds; stops=card.stops;
    fl_live=1;
    pw32(FA_TAIL,1);
    start=cyc;
    if (kind<3) begin
        // The previous page remains independently readable under a fault.
        fw_pi_slot=0;
        fw_bus(100+id,0,FA_PRIOR,204);
    end else begin
        case (kind)
            3,4: wait (fl_acks>40 && j_fill==3);
            5: wait (fl_acks==n*256);
            6: wait (dut.sd_list_inst.state==4'd11);
            7,8: wait (fl_stores>=512);
            9: wait (dut.list_status[21:16]==1);
            default: $fatal(1,"unknown interruption");
        endcase
    end
    inject=cyc;
    ack=fl_acks; write_count=fl_stores; fill=j_fill; prior_state=dut.sd_list_inst.state;
    case (kind)
        3,4,5,6,9: begin
            fj_interrupt(kind==4 || kind==6);
            unlock();
        end
        7: begin
            pw32(32'h1fff0010,32'hffffffff);
            if (dut.n64_scb.cfg_unlock) $fatal(1,"lock failed");
            unlock();
        end
        8: pw32(FA_CTL,0);
        default: begin end
    endcase
    polls=0;
    do begin
        prd32(FA_CTL,observed);
        polls++;
        if (observed[15]) repeat (5000) @(negedge clk);
        if (cyc-start>20000000) $fatal(1,"list recovery timeout %d %x",id,observed);
    end while (observed[15]);
    fl_live=0;
    if (observed[31:28]==8 && observed[21:16]==1 && observed[5:0]==1)
        $fatal(1,"interrupted job appears publishable %d %x",id,observed);
    if (kind<3 && (!observed[30] || observed[21:16]!=0 || observed[29]!=(kind==2)))
        $fatal(1,"lost fault %d %x",id,observed);
    if (kind>=3 && observed[31]) $fatal(1,"lost OFF %d %x",id,observed);
    if (fl_stores>n*256 || fl_stores>fl_acks || fl_stores%8 ||
        fl_acks-fl_stores>=8 || card.illegal || card.crcerr || ram.viol)
        $fatal(1,"bad interrupted drain %d %d %d",id,fl_acks,fl_stores);
    $display("FW_CANCEL,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
             id,kind,n,inject-start,prior_state,ack,write_count,fill,fl_acks,fl_stores,
             fl_under,fl_rx,observed,cyc-start,polls,card.cmds-issued,card.stops-stops);
    fa_release();
    // In the default boot policy an NMI selects the bootloader again.
    // Model the next boot's MCU handoff before allowing cartridge ROM PI.
    // A guest cannot perform the MCU register write itself.
    rget(6,cfg_before);
    if (cfg_before[1] || cfg_before[0]!=(kind==4 || kind==6))
        $fatal(1,"unexpected restart mapping %d %x",id,cfg_before);
    if (cfg_before[0]) rset(6,cfg_before & ~32'h1);
    rget(6,cfg_after);
    if (cfg_after[0] || cfg_after[11:1]!=cfg_before[11:1])
        $fatal(1,"cart mapping not ready %x",cfg_after);
    $display("FW_MAP,%0d,%0d,%0d",id,cfg_before,cfg_after);
    // A different LBA on the same destination requires complete overwrite.
    fw_pairing=0; fw_stage_only=0; fw_pi_slot=1; fw_sd_slot=1;
    fw_read(200+id,0,lba+256,n,1,0);
    fw_pairing=1; fw_stage_only=1;
    pw32(FA_CTL,32'h5353);
    fl_one(0,1,lba+512,n,0,0,-1);
    fw_pi_slot=1;
    fw_bus(300+id,0,lba+512,n);
    fa_release();
    $display("FW_REUSE,%0d,%0d",id,fw_payload_words);
endtask

task automatic fa_suite();
    int widths[0:2];
    int first,last;
    widths='{25,111,204};
    if (!$value$plusargs("FAFIRST=%d",first)) first=0;
    if (!$value$plusargs("FALAST=%d",last)) last=29;
    if (first<0 || last<first || last>29) $fatal(1,"bad range");
    fl_share=1; fw_pause=28; fw_arm=2;
    fw_stage_only=1; fw_pi_slot=0; fw_sd_slot=0;
    fw_read(99,0,FA_PRIOR,204,1,0);
    fw_pairing=1;
    for (int i=first;i<=last;i++)
        fa_one(i,i%10,widths[i/10]);
    $display("FW_CANCEL_OK,%0d,%0d",first,last);
endtask
