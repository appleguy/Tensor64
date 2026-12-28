// The host trace admits one outstanding SD job. Preserve its explicit
// confirmation even if internal HEAD changes while the previous PI owns AD.
bit fr_active;
int fr_origin,fr_next,fr_ready;

always @(negedge clk) if (fr_active && !fr_ready) begin
    if (dut.list_status[30] || cyc-fr_origin>4000000)
        $fatal(1,"integrated list error %x",dut.list_status);
    if (dut.list_status[21:16]==fr_next) begin
        if (dut.collect_pending || dut.sd_dma_scb.busy || dut.sd_scb.dat_busy)
            $fatal(1,"integrated list HEAD before drain");
        fr_ready=cyc;
    end
end

task automatic fr_suite();
    string manifest;
    int words,fd,n,op,run,req,lba,width,addr,delay,rc;
    int ordinal,prior,seed,active_run,active_req,active_lba,active_width,active_cart;
    int poll,returned,npi,concurrent,lead_at,prep;
    logic [31:0] st;
    if (!$value$plusargs("FWREADER=%s",manifest) ||
        !$value$plusargs("FWLIST=%d",fl_share) || fl_share<0 || fl_share>1)
        $fatal(1,"expected reader manifest and share control");
    fd=$fopen(manifest,"r");
    if (!fd || $fscanf(fd,"%d",n)!=1 || n<1 || n>16384) $fatal(1,"reader manifest");
    fw_stage_only=1; fw_pairing=1; fw_arm=2; fw_pause=28; fw_pi_slot=0;
    ordinal=0; npi=0; concurrent=0; active_req=-1;
    pw32(32'h1fff0050,fl_share ? 32'h5353 : 32'h5351);
    for (int seq=0;seq<n;seq++) begin
        rc=$fscanf(fd,"%d %d %d %d %d %d %d",op,run,req,lba,width,addr,delay);
        if (rc!=7 || width<2 || width>256 || addr<32'h10000000 ||
            addr+width*512>32'h13fe0000 || addr%512 || addr%131072+width*512>131072)
            $fatal(1,"invalid integrated geometry %d",seq);
        case (op)
            0: begin
                prior=ordinal%64;
                if (fr_active || dut.list_status[31:28]!=8 || dut.list_status[15] ||
                    dut.list_status[21:16]!=prior || dut.list_status[5:0]!=prior)
                    $fatal(1,"busy reader descriptor");
                active_req=req; active_run=run; active_width=width;
                active_lba=lba; active_cart=addr;
                fl_clear(0);
                fl_dst=addr-32'h10000000;
                lba_[prior]=lba; cnt_[prior]=width;
                fr_next=(prior+1)%64;
                seed=cyc;
                job(prior,fl_dst);
                fl_live=1;
                pw32(32'h1fff0054,fr_next);
                fr_origin=cyc; prep=fr_origin-seed; fr_ready=0; fr_active=1;
                ordinal++;
            end
            1: begin
                if (!fr_active || active_run!=run || active_req!=req || active_width!=width ||
                    active_lba!=lba || active_cart!=addr) $fatal(1,"reader confirm identity");
                wait (fr_ready!=0);
                poll=cyc;
                prd32(32'h1fff0050,st);
                returned=cyc;
                fr_active=0; fl_live=0;
                if (st[31:28]!=8 || st[21:16]!=fr_next || st[15] || st[5:0]!=fr_next ||
                    fl_rx!=width*512 || fl_acks!=width*256 || fl_stores!=fl_acks ||
                    fl_visits*(fl_share?8:1)!=fl_stores || fl_last_store>fr_ready)
                    $fatal(1,"invalid reader return %x",st);
                lba_[0]=lba; cnt_[0]=width;
                if (lbad(fl_dst,1)) $fatal(1,"wrong integrated source");
                $display("FR_SD,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                         seq,run,req,lba,width,addr,fr_next,prep,fr_origin,
                         fl_first_rx,fl_last_store,fr_ready,poll,returned,
                         fl_acks,fl_stores,fl_visits,fl_under,fl_stop,fl_peak,fl_peak_debt);
                active_req=-1;
            end
            2: begin
                fw_pi_slot=0;
                fw_pi_bias=addr-32'h12000000;
                if (fr_active) begin
                    if (active_run!=run || active_req==req ||
                        !(addr+width*512<=active_cart || active_cart+active_width*512<=addr))
                        $fatal(1,"integrated cart collision");
                    if (delay<798) $fatal(1,"invalid integrated launch");
                    while (cyc-fr_origin<delay-798) @(negedge clk);
                    concurrent++;
                end else if (delay) $fatal(1,"unexpected integrated lead");
                fw_bus(req,run,lba,width);
                npi++;
                words=fw_payload_words;
                lead_at=fr_active ? fw_payload_at-fr_origin : 0;
                $display("FR_PI,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                         seq,run,req,lba,width,addr,words,active_req,lead_at,fw_payload_at,cyc);
            end
            default: $fatal(1,"bad reader opcode");
        endcase
    end
    $fclose(fd);
    if (fr_active || card.crcerr || card.illegal || ram.viol || fails)
        $fatal(1,"reader did not finish");
    fa_release();
    $display("FR_OK,%0d,%0d,%0d,%0d,%0d,%0d",fl_share,n,ordinal,npi,concurrent,cyc);
endtask
