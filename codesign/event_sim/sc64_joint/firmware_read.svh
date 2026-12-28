// Firmware-shaped SPI traffic for ordinary SC64 reads. No descriptor list.
// The SPI master models register operations, not STM32 instruction timing.
// Physical PI request timing, cache work and RDRAM joins are outside these
// SD windows. The optional FWJOIN fixture defers payload PI to the CFG reply.
bit fw_stage_only, fw_pairing;
int fw_pi_slot, fw_sd_slot, fw_payload_words, fw_payload_at;
int fw_pi_bias=0;
bit fw_live, fw_sdram, fw_dma, fw_dat;
int fw_ack, fw_last_ack, fw_last_store, fw_words, fw_rx, fw_last_rx;
int fw_dma_end, fw_dat_end, fw_peak, fw_stop;
int fw_seen;
int fw_lat, fw_repeat;

always @(posedge clk) if (fw_live) begin
    if (dut.share || dut.sd_collect_inst.sel || dut.collect_pending ||
        dut.sd_list_inst.on || dut.burst_take || dut.burst_request)
        $fatal(1, "ordinary read entered descriptor/collector path");
    if (dut.sd_dma_mem_bus.ack) begin
        fw_ack++;
        fw_last_ack = cyc;
    end
    if (dut.memory_bram_inst.we_hi[0] || dut.memory_bram_inst.we_lo[0]) begin
        if (fw_sdram || !dut.memory_bram_inst.we_hi[0] || !dut.memory_bram_inst.we_lo[0] ||
            dut.memory_bram_inst.waddr[12:1] != fw_words)
            $fatal(1,"unexpected BRAM store at %d",fw_words);
        fw_words++;
        fw_last_store = cyc;
    end
end

always @(negedge clk) if (fw_live) begin
    if ({cs,ras,cas,we} == 4'b0100) begin
        if (!fw_sdram || dqm || ram.x != (25'h1000000 + fw_sd_slot*65536 + fw_words))
            $fatal(1,"unexpected SDRAM store at %d (%h)",fw_words,ram.x);
        fw_words++;
        fw_last_store = cyc;
    end
    if (dut.sd_top_inst.sd_dat_inst.rx_write) begin
        fw_rx++;
        fw_last_rx = cyc;
    end
    if (dut.sd_dma_scb.busy) fw_dma=1;
    else if (fw_dma && !fw_dma_end) fw_dma_end=cyc;
    if (dut.sd_scb.dat_busy) fw_dat=1;
    else if (fw_dat && !fw_dat_end) fw_dat_end=cyc;
    if (j_rx_level>fw_peak) fw_peak=j_rx_level;
    if (dut.sd_scb.clock_stop) fw_stop++;
end

task automatic fw_command(input int cmd, input int arg);
    logic [31:0] scr;
    rset(17,arg); rset(18,cmd);
    do rget(16,scr); while (scr[2]);
    if (cmd==12) do rget(16,scr); while (scr[4]);
    // The release C routine discards CMD12's return. Record only clean stops here.
    if (scr[3]) $fatal(1,"response error CMD%0d",cmd);
endtask

task automatic fw_pi(input int lba,input int count,input bit staged);
    logic [15:0] value;
    int pi_base;
    pi_base = staged ? 32'h12000000 : 32'h1ffe0000;
    for (int s=0;s<count;s++) begin
        // Stock bench read/address clocks. One 512-byte page per address.
        paddr(pi_base + s*512);
        for (int i=0;i<512;i+=2) begin
            rd=0; pc(19);
            value={card.data(lba+s,i),card.data(lba+s,i+1)};
            if (!dut.n64_top_inst.n64_pi_inst.ad_oe_mux || ad !== value)
                $fatal(1,"PI data mismatch sector %0d byte %0d got %h expected %h",s,i,ad,value);
            fw_seen++;
            rd=1; pc(4);
        end
        aleh=1; pc(8);
    end
endtask

// DMA-shaped payload only. The RCP, cache and RDRAM are not simulated.
// Match LAT/PWD/PGS/RLS, with optional idle between 128-byte RCP buffers.
// PI register fields count cycles minus one. As in fburst, address release
// takes one cycle before LAT and there are 14 other framing cycles per page.
// Phase replay for the native staged payload. Collect the actual producer
// write time of each slot. /RD captures the NEXT halfword on its rising
// edge. Checking only synchronized occupancy at the word's own sample can
// miss a stale or coincident previous capture.
int fw_target=-1, fw_shift;
bit fw_track;
int fw_ref_tick, fw_pre_tick, fw_act_tick, fw_pre_prev, fw_act_prev;
int fw_ph_refs, fw_ph_acts, fw_ph_put, fw_ph_tag [0:15];
int fw_at, fw_age_ref, fw_age_pre, fw_age_act, fw_prior_pre, fw_prior_act;
int fw_ph_min, fw_ph_low;
longint fw_ph_age, fw_ph_ps [0:15];

always @(posedge clk) if (fw_track && dut.n64_top_inst.n64_pi_inst.fast_mem_write) begin
    if (fw_ph_put[3:0]!==dut.n64_top_inst.n64_pi_inst.fast_wptr[3:0])
        $fatal(1,"nonconsecutive PI producer");
    fw_ph_tag[fw_ph_put[3:0]] <= fw_ph_put;
    fw_ph_ps[fw_ph_put[3:0]] <= longint'($realtime*1000.0);
    fw_ph_put++;
end
always @(negedge clk) if (fw_track) begin
    case ({cs,ras,cas,we})
        4'b0001: begin fw_ref_tick=cyc; fw_ph_refs++; end
        4'b0010: begin fw_pre_prev=fw_pre_tick; fw_pre_tick=cyc; end
        4'b0011: begin fw_act_prev=fw_act_tick; fw_act_tick=cyc; fw_ph_acts++; end
        4'b0100: $fatal(1,"unexpected write during payload");
        default: begin end
    endcase
    if (dut.share || dut.sd_list_inst.on || dut.sd_dma_scb.busy || dut.burst_request)
        $fatal(1,"SD active during phase read");
end

task automatic fw_phase_start();
    @(negedge clk);
    while (j_rc!=fw_target) @(negedge clk);
    #(fw_shift * 0.001);
    if (j_rc!=fw_target) $fatal(1,"phase slip");
    fw_ph_min=32; fw_ph_age=64'h7fff_ffff_ffff_ffff;
    fw_ref_tick=-10000; fw_pre_tick=-10000; fw_act_tick=-10000;
    fw_pre_prev=-10000; fw_act_prev=-10000;
    fw_ph_refs=0; fw_ph_acts=0; fw_ph_put=0;
    fw_track=1;
endtask

task automatic fw_phase_sample(input int i);
    int slot;
    longint age;
    slot=(i+1)%16;
    if (dut.n64_top_inst.n64_pi_inst.fast_rnext[3:0]!==slot[3:0] ||
        fw_ph_tag[slot]!==i+1 || j_available<2 || j_available>16)
        $fatal(1,"unavailable next word phase %0d index %0d fill %0d",fw_target,i+1,j_available);
    age=longint'($realtime*1000.0)-fw_ph_ps[slot];
    if (j_available<fw_ph_min) fw_ph_min=j_available;
    if (age<fw_ph_age) begin
        fw_ph_age=age; fw_at=i+1; fw_ph_low=j_available;
        fw_age_ref=cyc-fw_ref_tick; fw_age_act=cyc-fw_act_tick; fw_age_pre=cyc-fw_pre_tick;
        fw_prior_act=cyc-fw_act_prev; fw_prior_pre=cyc-fw_pre_prev;
    end
endtask

int fw_arm, fw_pause;
task automatic fw_bus(input int id,input int offset,input int lba,input int count);
    logic [31:0] state, pi_addr;
    logic [15:0] value;
    int lat, pwd, pgs, rls, pages, words, start, span, restore, ready, low;
    bit fast;
    fast = fw_arm==2;
    case (fw_arm)
        0: begin lat=5;  pwd=12; pgs=15; rls=2; pi_addr=32'h1ffe0000; end
        1: begin lat=64; pwd=18; pgs=7;  rls=3; pi_addr=32'h12000000; end
        2: begin lat=40; pwd=0;  pgs=15; rls=0; pi_addr=32'h12000000; end
        default: $fatal(1,"unknown payload mode");
    endcase
    if (fast) pi_addr+=fw_pi_slot*131072+fw_pi_bias;
    fw_payload_words=0;
    low=-1;
    ready=cyc;
    if (fast) begin
        prd32(32'h1fff0040,state);
        if (state[31:16]!==16'h5b00) $fatal(1,"FAST already active");
        arm(6);
        prd32(32'h1fff0040,state);
        if (state!==32'h5b06001f) $fatal(1,"FAST arm %h",state);
    end
    if (fw_target>=0) fw_phase_start();
    start=cyc; fw_payload_at=cyc; pages=0;
    for (int w=0;w<count*256;w+=words) begin
        words=1<<(pgs+1);
        if (words>count*256-w) words=count*256-w;
        pages++;
        aleh=1; alel=1; add=pi_addr[31:16]; adoe=1; pc(4);
        aleh=0; add=pi_addr[15:0]; pc(4);
        alel=0; #16 adoe=0; pc(lat);
        for (int i=w;i<w+words;i++) begin
            rd=0; #((pwd+1)*T-1);
            value={card.data(lba+i/256,(i%256)*2),card.data(lba+i/256,(i%256)*2+1)};
            if (dut.n64_top_inst.n64_pi_inst.fast_sel!==fast ||
                !dut.n64_top_inst.n64_pi_inst.ad_oe_mux || ad!==value)
                $fatal(1,"payload %0d arm %d word %0d got %h expected %h",id,fw_arm,i,ad,value);
            fw_payload_words++;
            if (!fw_pairing) fw_seen++;
            #1;
            if (fw_track && i+1<count*256) fw_phase_sample(i);
            rd=1; pc(rls+1);
            if (fw_pause && (i%64)==63 && i+1<count*256) pc(fw_pause);
        end
        pc(2); aleh=1; pc(4);
        pi_addr+=words*2;
    end
    fw_track=0;
    span=cyc-start; restore=cyc;
    if (fast) begin
        prd32(32'h1fff0040,state);
        if (state[31:16]!==16'h5b06) $fatal(1,"lost FAST ownership");
        low=state[4:0];
        arm(0);
        prd32(32'h1fff0040,state);
        if (state!==32'h5b00001f) $fatal(1,"failed FAST off");
    end
    if (fw_target>=0)
        $display("FW_PHASE,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
            id,fw_target,fw_shift,fw_pause,low,fw_ph_min,fw_ph_age,fw_at,fw_ph_low,fw_age_ref,
            fw_age_pre,fw_age_act,fw_prior_pre,fw_prior_act,fw_ph_refs,fw_ph_acts);
    $display("FW_BUS,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
        id,offset,fw_arm,lat,pwd,pgs,rls,pages,fw_pause,start-ready,span,cyc-restore,low,fw_payload_words);
endtask

task automatic fw_read(input int id,input int offset,input int lba,input int count,
                       input bit staged,input bit fault);
    logic [31:0] sr;
    int start, returned, sync, stopped, reads, blocks0, cmds0, stops0, dst, finish;
    int err;
    if (count<1 || count>256 || (!staged && count>16)) $fatal(1,"geometry");
    dst = staged ? 32'h02000000+fw_sd_slot*131072 : 32'h05000000;
    fw_sdram=staged; fw_ack=0; fw_words=0; fw_dma=0; fw_dat=0; fw_rx=0;
    fw_dma_end=0; fw_dat_end=0; fw_last_ack=0; fw_last_store=0; fw_last_rx=0;
    fw_stop=0; fw_peak=0; fw_seen=0; reads=0;
    if (fault) card.bad_crc=lba+count-1;
    blocks0=card.blocks; cmds0=card.cmds; stops0=card.stops;
    fw_live=1;
    start=cyc;
    rset(23,((count-1)<<4) | 5);
    rset(24,dst); rset(25,count*512); rset(26,5);
    fw_command(18,lba);
    returned=cyc;
    // sd_sync: DAT status precedes each DMA status read.
    err=0;
    forever begin
        rget(23,sr); reads++;
        if (!sr[12]) begin
            if (sr[13]) begin
                err=1;
                rset(26,2);
                do rget(26,sr); while (sr[3]);
                rset(23,9);
                break;
            end
            rget(26,sr);
            if (!sr[3]) break;
        end
        if (cyc-start>5000000) $fatal(1,"missing SD sync %0d",id);
    end
    sync=cyc;
    if (fault != err) $fatal(1,"mismatched DAT outcome %d",id);
    fw_command(12,0);
    stopped=cyc;
    fw_live=0;
    if (card.cmds-cmds0!=2 || card.stops-stops0!=1 || card.crcerr || card.illegal ||
        !fw_dma_end || !fw_dat_end || ram.viol) $fatal(1,"incomplete read");
    if (!fault) begin
        if (fw_rx!=count*512 || fw_words!=count*256 || fw_ack!=fw_words ||
            fw_last_store>sync || fw_dma_end>sync || fw_dat_end>sync)
            $fatal(1,"bad drain %d %d %d %d %d",id,fw_words,fw_ack,fw_rx,fw_last_store-sync);
        lba_[0]=lba; cnt_[0]=count;
        if (lbad(dst,1)!=0) $fatal(1,"wrong landing bytes");
        if (!fw_stage_only) begin
            if (fw_arm<0) fw_pi(lba,count,staged);
            else fw_bus(id,offset,lba,count);
        end
    end
    finish=cyc;
    $display("FW,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
        id,offset,lba,count,staged,fault,returned-start,fw_last_rx-start,fw_last_store-start,
        fw_last_ack-start,fw_dma_end-start,fw_dat_end-start,sync-start,stopped-start,finish-stopped,
        reads,fw_rx,fw_words,fw_ack,fw_seen,fw_peak,fw_stop,card.blocks-blocks0,
        card.cmds-cmds0,card.stops-stops0);
endtask

task automatic fw_catalog();
    int sizes[0:2], more[0:10];
    int lba, left, n, rep, id, offset;
    bit staged;
    sizes[0]=204; sizes[1]=158; sizes[2]=25;
    for (id=0;id<24;id++) begin
        rep=(id%8)/2;
        if (rep>=fw_repeat) continue;
        staged = (id%8) inside {1,2,4,7};
        lba=6888736 + rep*256; left=sizes[id/8]; offset=0;
        while (left>0) begin
            n=staged || left<=16 ? left : 16;
            fw_read(id,offset,lba+offset,n,staged,0);
            offset+=n; left-=n;
        end
    end
    // Independent range and failure controls. A failed job must never feed PI.
    fw_read(24,0,6888736,1,0,0);
    fw_read(25,0,6888736,1,1,0);
    fw_read(26,0,6888736,256,1,0);
    fw_read(27,0,6888736,16,0,1);
    fw_read(28,0,6888736,16,0,0);
    fw_read(29,0,6888736,25,1,1);
    fw_read(30,0,6888736,25,1,0);
    if ($test$plusargs("FWALL")) begin
        // Remaining positive callback lengths in the native b18 report.
        more='{2,5,8,13,14,20,38,143,157,203,205};
        for (int t=0;t<11;t++) begin
            left=more[t]; offset=0;
            while (left>0) begin
                n=left<=16 ? left : 16;
                fw_read(31+2*t,offset,6888736+offset,n,0,0);
                offset+=n; left-=n;
            end
            fw_read(32+2*t,0,6888736,more[t],1,0);
        end
    end
endtask

task automatic fw_suite();
    int gap, rate;
    int lba, left, n, rep, id, offset;
    if (!$value$plusargs("FWCLK=%d",rate)) rate=3;
    if (!$value$plusargs("FWGAP=%d",gap)) gap=10;
    if ((rate!=2 && rate!=3) || gap<1 || gap>1500) $fatal(1,"invalid SD clock or gap");
    card.gap=gap;
    rset(6,0); rset(16,rate); n64_reset=1; #5000; unlock();
    if (!$value$plusargs("FWLAT=%d",fw_lat)) fw_lat=10000;
    if (!$value$plusargs("FWREPS=%d",fw_repeat)) fw_repeat=4;
    if (fw_lat<1 || fw_lat>100000 || fw_repeat<1 || fw_repeat>4) $fatal(1,"bad controls");
    card.lat=fw_lat;
    if ($test$plusargs("FWREADER=")) begin
        fr_suite();
    end else if ($test$plusargs("FWCANCEL")) begin
        fa_suite();
    end else if ($test$plusargs("FWPAIR=")) begin
        fw_pair_suite();
    end else if ($test$plusargs("FWJOIN=")) begin
        fw_join_suite();
    end else if ($test$plusargs("FWPHASE")) begin
        int steps;
        if (!$value$plusargs("FWPAUSE=%d",fw_pause)) fw_pause=28;
        if (!$value$plusargs("FWSHIFT=%d",fw_shift)) fw_shift=1000;
        if (!$value$plusargs("FWSTEPS=%d",steps)) steps=782;
        if (steps<1 || steps>782 || fw_pause<0 || fw_pause>128 || fw_shift<1 || fw_shift>=5000)
            $fatal(1,"invalid phase controls");
        // Load once over ordinary firmware and validate the entire span at
        // boot timing. Every following launch re-arms and restores mode 6.
        fw_arm=1;
        fw_read(0,0,6888736,205,1,0);
        fw_arm=2;
        for (int t=0;t<steps;t++) begin
            fw_target=(t*782)/steps; fw_seen=0;
            fw_bus(t+1,0,6888736,205);
        end
        $display("FW_PHASE_OK,%0d,%0d,%0d",steps,fw_shift,fw_pause);
    end else if ($test$plusargs("FWTRIPLE")) begin
        int widths[0:14];
        widths='{1,2,5,8,13,14,20,25,38,143,157,158,203,204,205};
        if (!$value$plusargs("FWPAUSE=%d",fw_pause)) fw_pause=0;
        if (fw_pause<0 || fw_pause>128 || fw_repeat!=2) $fatal(1,"bad PI controls");
        for (id=0;id<90;id++) begin
            rep=(id/3)%2;
            fw_arm=rep ? 2-id%3 : id%3;
            lba=6888736+rep*256; left=widths[id/6]; offset=0;
            while (left>0) begin
                n=fw_arm!=0 || left<=16 ? left : 16;
                fw_read(id,offset,lba+offset,n,fw_arm!=0,0);
                offset+=n; left-=n;
            end
        end
    end else begin
        fw_arm=-1;
        fw_catalog();
    end
    $display("FW_SETTINGS,%0d,%0d",rate,gap);
    $display("FW_OK,%0d,%0d,%0d,%0d,%0d",fw_lat,fw_repeat,card.cmds,card.stops,ram.viol);
endtask
