// A layer uses a real modulo-64 ring and four ranks sharing scratch space.
// Only PI status reads and previously joined bytes can release more work.
int ld_rank[0:RP_MAX-1], ld_off[0:RP_MAX-1], ld_want[0:RP_MAX-1];
int ld_ack[0:4], ld_sent, ld_primed, ld_action, ld_reads, ld_catchup;
int ld_poll_width, ld_interval, ld_posted;
bit ld_fixed;

task automatic ld_until(input int target_tick);
    int delta;
    delta = target_tick - (cyc-rp_origin);
    if (delta > 0) #(10*delta);
endtask

// INSERT_REPAIR_TASKS

task automatic ld_poll(input int kind, input int span);
    int launch, next_head, returned;
    launch = cyc-rp_origin;
    prd32(32'h1fff_0050, ls);
    returned = cyc-rp_origin;
    rp_polls++;
    next_head = (ls[21:16]-rp_ring_origin)&63;
    if (ls[30] && rr_job>=0) rr_restart(launch,span,returned,next_head);
    else if (ls[30:28] || !ls[31] || next_head < rp_seen || next_head > ld_sent ||
            ls[5:0] != ((ld_sent+rp_ring_origin)&63) || rp_polls > 100000)
        $fatal(1,"invalid observed ledger status %h", ls);
    ld_until(launch+span);
    while (rp_seen < next_head) begin
        rp_visible[rp_seen] = cyc-rp_origin;
        rp_poll_begin[rp_seen] = launch;
        rp_seen++;
    end
    $display("LREAD,%0d,%0d,%0d,%0d,%0d,%0d,%0d",ld_action,kind,launch,returned,
             cyc-rp_origin,rp_seen,ld_sent);
endtask

task automatic ld_require(input int need);
    if (need > ld_sent) $fatal(1, "waiting for unpublished HEAD %0d", need);
    while (rp_seen < need) begin
        #(10*ld_interval);
        ld_poll(4,ld_poll_width);
        ld_catchup++;
    end
endtask

task automatic ld_join(input int index);
    int r, old;
    r = ld_rank[index];
    // High chunk may have joined before the low chunk of the same band.
    do begin
        old = ld_ack[r];
        for (int j=0; j<=index; j++) begin
            if (ld_rank[j] == r && ld_off[j] == ld_ack[r])
                ld_ack[r] += rp_bytes[j];
        end
    end while (old != ld_ack[r]);
    if (ld_ack[r] != ld_want[index]) $fatal(1,"noncontiguous joint ACK %0d",index);
endtask

task ledger_suite;
    string fname;
    int f,n,events,bundle,delay,price,expected,total,tail_ticks;
    int kind,item,gap,span,need,p,q,gate0,gate1,gate2,gate3;
    int start_at,wire_at,wire_end,first_stops,first_cmds;
    int prior,iteration,prefix,break_after,early_count,early_period;
    bit demand_only;
    int capture;
    capture=-1;
    frame_mode=handoff_file!=0 || $test$plusargs("FRAME");
    if (handoff_file) capture=0;
    if ($value$plusargs("RAM_TRACE=%d",capture) && !(capture inside {0,11})
        && !(frame_mode && (capture inside {75,139,203,233,235}))) $fatal(1,"invalid layer trace configuration");
    if (frame_mode && (capture<0 || follow_mode || $test$plusargs("FAIL_JOB=") ||
        $test$plusargs("FIXED"))) $fatal(1,"invalid frame controls");
    if (handoff_file) begin
        if (capture || frame_after || frame_layers!=12 || card.cmds!=handoff_phase+2*frame_jobs)
            $fatal(1,"invalid live handoff");
        f=handoff_file;
        tail_ticks=handoff_tail;
        $display("FHANDOFF,%0d,%0d,%0d,%0d",cyc,frame_jobs,card.cmds,dut.sd_list_inst.head);
    end else begin
        if (!$value$plusargs("LD=%s", fname)) $fatal(1,"missing layer");
        f = $fopen(fname,"r");
        if (!f) $fatal(1,"unreadable layer");
        frame_layers=1;
        if (frame_mode) frame_load(f);
    end
    for (frame_index=0; frame_index<frame_layers; frame_index++) begin
    if (frame_mode) begin
        if (rp_streak || rp_live || rp_in) $fatal(1,"unfinished previous layer");
        frame_reset();
    end
    n = $fscanf(f,"%d %d %d %d %d %d %d",ld_primed,rp_n,rp_count,events,bundle,ld_poll_width,ld_interval);
    ld_fixed = $test$plusargs("FIXED");
    // Suppress the hint on just one predecessor in a matched pair.
    if (!$value$plusargs("BREAK_AFTER=%d",break_after)) break_after=-1;
    if (break_after < -1 || break_after>=rp_n-1 || (break_after>=0 && follow_mode!=4))
        $fatal(1,"invalid continuation control");
    if (!$value$plusargs("EARLY=%d",early_count)) early_count=0;
    if (!$value$plusargs("EARLY_PERIOD=%d",early_period)) early_period=0;
    if (frame_mode && ($fscanf(f,"%d %d %d",early_count,early_period,frame_quiet)!=3 ||
            frame_quiet<0 || frame_quiet>100000000))
        $fatal(1,"bad layer cadence");
    if (early_period < 0 || early_period > 100000 || (early_period && !early_count))
        $fatal(1,"invalid early HEAD cadence");
    demand_only = $test$plusargs("DEMAND_ONLY");
    if (demand_only && (early_count <= 0 || follow_mode != 4 || break_after >= 0))
        $fatal(1,"demand-only hints need a live early list and no other overrides");
    if (early_count < 0 || early_count>8 || early_count>=rp_n)
        $fatal(1,"invalid number of early jobs");
    if (n != 7 || ld_primed < 0 || ld_primed > 63 || rp_n < 1 || rp_n > 44 ||
        rp_count < 1 || rp_count > RP_MAX || events < rp_count || events > 20000 ||
        ld_interval < 1 || ld_poll_width < 1 || !(follow_mode inside {0,4}) ||
        card.paid < 0 || card.paid > 100 || (!follow_mode && card.paid))
        $fatal(1, "invalid ledger header");
    card.lat = 500; card.gap = 4; card.ncr = 5; GAPNS = 450;
    // Controlled short-frame intervention. The paired generator removes
    // the same card clocks from the command's initial delay.
    if ($test$plusargs("DEFER_TO_GAPS")) begin
        if (handoff_file || !frame_mode || frame_layers!=1 ||
                !(capture inside {203,233,235})) $fatal(1,"expected an isolated phase capture");
        card.gap=20;
    end
    if (frame_index==0 && !handoff_file) begin
        rset(6,0); rset(16,3); n64_reset = 1; #5000; unlock(); arm(6);
        prior = cyc;
        pw32(32'h1fff_0050, 32'h5353);
        tail_ticks = cyc-prior;
    end
    // Align the starting ring position via isolated, ordinary CMD17s.
    // With a leading list the cursor here is the start of that list.
    if (frame_mode) begin
        if (ld_primed!=((frame_jobs+handoff_phase)&63) || dut.sd_list_inst.head!=ld_primed ||
            frame_jobs+rp_n>528 || card.stops!=frame_jobs)
            $fatal(1,"frame cursor lost");
        if (!frame_index && !handoff_file) frame_arm(capture);
    end else if (ld_primed) begin
        for (int j=0;j<ld_primed;j++) begin
            lba_[j] = 800000+2*j; cnt_[j] = 1;
            job(j,32'h0010_0000 + 512*j);
        end
        pw32(32'h1fff_0054,ld_primed);
        lwait(20000);
        if (ls[30:28] || ls[15] || ls[21:16] != ld_primed || ls[5:0] != ld_primed ||
                card.cmds != ld_primed || card.stops || joins) $fatal(1,"ring alignment failed");
    end
    rp_ring_origin = ld_primed;
    first_cmds = card.cmds; first_stops = card.stops;
    total = 0; expected = 0;
    for (int i=0;i<rp_n;i++) begin
        n=$fscanf(f,"%d %d %d %d",rp_base[i],cnt_[i],lba_[i],price);
        if (n != 4 || cnt_[i] < 2 || cnt_[i] > 256 || price < 1 || price > 100000 ||
                rp_base[i] % 512 || rp_base[i]<0 || rp_base[i]+512*cnt_[i] > 'h4000000)
            $fatal(1,"invalid command %0d",i);
        total += 512*cnt_[i];
        card.service[frame_jobs+i] = price;
        if (!frame_mode) for (int k=0;k<cnt_[i]*512;k+=2)
            ram.mem[(rp_base[i]+k)/2] = ~rp_pattern(lba_[i]*512+k);
    end
    for (int i=0;i<rp_count;i++) begin
        n=$fscanf(f,"%d %d %d %d %d %d %d %d",rp_addr[i],rp_bytes[i],rp_need[i],rp_src[i],
                  ld_rank[i],ld_off[i],ld_want[i],prefix);
        if (n != 8 || rp_need[i]<0 || rp_need[i]>rp_n || ld_rank[i]<0 || ld_rank[i]>4 ||
                (ld_rank[i]==4 && (!early_count || rp_need[i] || prefix!=1)) ||
                (ld_rank[i]<4 && rp_need[i]<early_count) || prefix<0 || prefix>2 ||
                rp_bytes[i]<=0 || rp_bytes[i]%8 || rp_addr[i]%8 || rp_addr[i]<0 ||
                rp_addr[i]+rp_bytes[i] > 'h4000000 || rp_addr[i]%131072+rp_bytes[i]>131072)
            $fatal(1,"invalid PI geometry %0d",i);
        expected += rp_bytes[i];
        // 0 = cold, 1 = previously resident, 2 = supplied by this early SD list.
        if (prefix == 1 && !frame_mode)
            for (int k=0;k<rp_bytes[i];k+=2) ram.mem[(rp_addr[i]+k)/2]=rp_pattern(rp_src[i]+k);
    end
    rr_arm();
    if (frame_mode) begin
        if (frame_quiet>0) #(10*frame_quiet);
        if (!handoff_file || handoff_mode>=0) pwr(32'h1fff_001e, 16'('h6201+2*frame_index));
        $display("FOPEN,%0d,%0d,%0d",frame_index,frame_quiet,frame_jobs);
    end else if (capture>=0) rp_trace_begin(capture);
    card.use_service = 1;
    nread=0; nbad=0; minfill=99; rp_origin=cyc; rp_live=1;
    $display("LSTART,%0d,%0d,%0d,%0d,%0d,%0d,%0d",rp_origin,ld_primed,rp_n,rp_count,
             follow_mode,card.paid,ld_fixed);
    for (ld_action=0;ld_action<events;ld_action++) begin
        n=$fscanf(f,"%d %d %d %d %d %d %d %d %d %d %d",kind,item,gap,span,need,p,q,
                  gate0,gate1,gate2,gate3);
        if (n != 11 || gap<0 || span<1) $fatal(1,"invalid event %0d",ld_action);
        if (kind == 2) begin
            iteration=0;
            if (need>ld_sent || q<0 || q>gap) $fatal(1,"invalid idle dependency");
            // HEAD can remove an idle poll, never a preceding CPU gate.
            start_at=cyc-rp_origin;
            if (q) #(10*q);
            while (ld_fixed ? (iteration<p) : (rp_seen<need)) begin
                if (early_period && ld_posted == 1) begin
                    // Round each early launch from its Count offset. The
                    // subsequent demand loop has its own polling period.
                    // The optional first-miss preparation occupies whole
                    // scheduled slots. A ready first read never pays for it.
                    if (item<0 || item>100) $fatal(1,"invalid early retry slots");
                    ld_until(start_at+gap+rr_early_pause+
                        int'((64'd32*(iteration+(iteration ? item : 0))*early_period+7)/15));
                end else begin
                    delay = iteration ? ld_interval : gap-q;
                    if (delay) #(10*delay);
                end
                ld_poll(2,span);
                iteration++;
            end
            $display("LIDLE,%0d,%0d,%0d,%0d,%0d",ld_action,start_at,q,iteration,cyc-rp_origin);
        end else begin
            if (gap) #(10*gap);
            ld_require(need);
            start_at=cyc-rp_origin;
            case (kind)
            0: begin
                if (ld_sent != item || p<1 || item+p>rp_n || ld_ack[0]<gate0 ||
                    ld_ack[1]<gate1 || ld_ack[2]<gate2 || ld_ack[3]<gate3)
                    $fatal(1,"premature publication %0d",item);
                for (int j=item;j<item+p;j++) begin
                    if (j==break_after || (demand_only && j<early_count)) follow_mode=0;
                    job(j,rp_base[j]);
                    if (j==break_after || (demand_only && j<early_count)) begin
                        if (demand_only) $display("LNOHINT,%0d",j);
                        else $display("LBREAK,%0d",j);
                        follow_mode=4;
                    end
                end
                ld_until(start_at+span-tail_ticks);
                ld_sent+=p;
                pw32(32'h1fff_0054,(ld_sent+rp_ring_origin)&63);
                ld_posted++;
                $display("LPOST,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",ld_action,item,
                        ld_sent,start_at,cyc-rp_origin,rp_seen,ld_ack[0],ld_ack[1],ld_ack[2],ld_ack[3]);
            end
            1: ld_poll(1,span);
            3: begin
                if (item != ld_reads || rp_need[item] != need) $fatal(1,"bad read ordinal");
                ld_until(start_at+p);
                wire_at=cyc-rp_origin;
                rp_slot=item; rp_floor=99; rp_in=1;
                fburst(32'h1000_0000+rp_addr[item],rp_bytes[item]/2,27.83,40,0);
                rp_in=0; wire_end=cyc-rp_origin;
                ld_until(start_at+span);
                ld_until(wire_end+q);
                // Projection traffic owns no expert ACK bytes.
                if (ld_rank[item] != 4) ld_join(item);
                ld_reads++;
                $display("LPI,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",ld_action,
                    item,rp_seen,start_at,wire_at,rp_first_tick,wire_end,cyc-rp_origin,rp_floor,
                    ld_ack[ld_rank[item]],rp_addr[item],rp_bytes[item]);
            end
            default: $fatal(1,"unknown layer event");
            endcase
        end
    end
    ld_require(rp_n);
    rp_live=0;
    for (int r=0;r<4;r++) if (ld_ack[r] != bundle) $fatal(1,"incomplete rank %0d",r);
    for (int i=0;i<rp_n;i++) begin
        $display("LRX,%0d,%0d",i,rp_rx_first[i]);
        $display("RSD,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                i,rp_base[i],cnt_[i],rp_first[i],rp_rx[i],rp_ack[i],rp_end[i],
                rp_post[i],rp_poll_begin[i],rp_visible[i]);
    end
    $display("LEND,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
             cyc-rp_origin,nread,rp_wrong,nbad,rp_oe,rp_underflow,rp_dq_bad,ram.viol,rp_badaddr,
             rp_badgroup,rp_early,rp_visits,rp_polls,ld_catchup,ld_posted,rp_stopped,rp_refresh,
             card.cmds-first_cmds,card.stops-first_stops,joins,rp_under);
    if (fails || rp_badaddr || rp_badgroup || rp_early || rp_dq_bad || ram.viol || rp_seen != rp_n ||
        rp_tx != rp_n || rp_last_hw != rp_n || rp_byte || rp_rx_byte || rp_ac_byte ||
        rp_rx_job != rp_n || rp_ac_job != rp_n || rp_visits*16 != total || nread*2 != expected ||
        rp_oe || rp_underflow || card.illegal || card.crcerr || rp_wrong || nbad ||
        ld_sent != rp_n || ld_reads != rp_count || ld_posted != (early_count ? 8 : 7) ||
        rr_done!=(rr_job>=0) || card.stops-first_stops+joins != rp_n+rr_done ||
        card.cmds-first_cmds != 2*(card.stops-first_stops) ||
        dut.sd_list_inst.error || dut.collect_pending || dut.sd_dma_scb.busy || dut.sd_scb.dat_busy ||
        dut.sd_scb.clock_stop || dut.sd_list_inst.carried) $fatal(1,"invalid layer completion");
    if (frame_mode) begin
        frame_jobs+=rp_n;
        if (!handoff_file || handoff_mode>=0) pwr(32'h1fff_001e, 16'('h6202+2*frame_index));
        $display("FEND,%0d,%0d,%0d",frame_index,cyc,frame_jobs);
    end else if (capture>=0) rp_trace_finish(capture);
    if (frame_mode) $display("LEDGER_OK");
    end
    $fclose(f);
    if (handoff_file) begin
        if (card.cmds!=handoff_phase+2*frame_jobs || card.stops!=frame_jobs ||
            dut.sd_list_inst.head!=((handoff_phase+frame_jobs)&63))
            $fatal(1,"incorrect handoff cursor");
        $display("FRETURN,%0d,%0d,%0d,%0d",cyc,card.stops,card.cmds,dut.sd_list_inst.head);
        if (handoff_mode>=0) handoff_read();
    end else if (frame_mode && (capture inside {203,233,235})) begin
        if (frame_after) $fatal(1,"diagnostic layer must end at close marker");
        handoff_mode=capture;
        handoff_read();
    end else if (frame_mode) frame_read(capture);
    pw32(32'h1fff_0050,0);
    arm(0);
    if (frame_mode) $display("FRAME_OK");
    else $display("LEDGER_OK");
endtask
